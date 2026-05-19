#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于 ASR 替换 + GPT 润色的 Caption 修正流程

1. 先用 fix_caption_with_asr 的逻辑对 caption 做 ASR 替换（首句/末句及删除不匹配句）
2. 若 caption 有改动，则调用 GPT 对替换后的 caption 做最小限度润色，保证通顺、有逻辑
   （尤其当部分对话被删除导致引号为空时，由 GPT 微调上下文使段落仍通顺）

输入给大模型：caption（替换后或原始）、dialog、asr
输出：新的 caption（仅输出润色后的整段 caption 文本）

数据格式兼容：
- 有 caption 时用 caption 作为待润色内容；
- 无 caption 时用 solution 作为待润色内容（如 ov3v2_filtered_video_exists-mtd.jsonl）。
输出保留输入全部字段（query、solution、videos、audios、events、dialog、asr、mtd_transcription 等），
仅新增/更新 caption（润色结果）及可选 caption_original（原始待润色文本）。

API 调用方式仿照 eval-gpt-oss-talk-cpper-v2.py（INF_API_* 环境变量 + chat/completions）
"""

import os
import sys
import re
import json
import argparse
import asyncio
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

# 保证从 utils 目录可导入 fix_caption_with_asr
_utils_dir = Path(__file__).resolve().parent
if str(_utils_dir) not in sys.path:
    sys.path.insert(0, str(_utils_dir))
from fix_caption_with_asr import process_item as asr_process_item

import aiohttp
from tqdm import tqdm

# ===== 配置（与 eval-gpt-oss-talk-cpper-v2.py 一致）=====
INF_API_KEY = os.getenv("INF_API_KEY", "m9/aCBFAy4sHzMD27018GKgHqCunpP+UtZawVRGg1O4=")
INF_API_BASE = os.getenv("INF_API_BASE", "https://98qqgohodcpgcqbgmqbhbqmokacdjhce.openapi-qb.sii.edu.cn/v1")
INF_MODEL = os.getenv("INF_MODEL", "default")
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "300"))
EVAL_TEMPERATURE = float(os.getenv("EVAL_TEMPERATURE", "0"))
EVAL_TOP_P = float(os.getenv("EVAL_TOP_P", "1"))
EVAL_TOP_K = int(os.getenv("EVAL_TOP_K", "1"))
CHAT_COMPLETIONS_URL = f"{INF_API_BASE.rstrip('/')}/chat/completions"
DEFAULT_MAX_WORKERS = int(os.getenv("MAX_WORKERS", "8"))
# 错误重试：单次 API 请求重试次数；单条任务失败后整体重试次数
DEFAULT_API_RETRIES = int(os.getenv("API_RETRIES", "5"))
DEFAULT_TASK_RETRIES = int(os.getenv("TASK_RETRIES", "3"))

# 过滤 <think>...</think>
THINK_PATTERN = re.compile(r"<think>[\s\S]*?</think>", flags=re.IGNORECASE)
# 模型可能返回的 <|channel|>analysis<|message|>...<|channel|>final<|message|>实际caption，需只取 final 后的内容
CHANNEL_FINAL_PATTERN = re.compile(
    r"<\|channel\|>\s*final\s*<\|message\|>(.*)",
    re.DOTALL | re.IGNORECASE,
)
# 所有 <|xxx|> 标签，用于清理
TAG_PATTERN = re.compile(r"<\|[^|]+\|>")
# ASR 中的 [时间戳]、[说话人] 等，需整段剔除
ASR_BRACKET_PATTERN = re.compile(r"\[[^\]]*\]")


def strip_asr_brackets(text: str) -> str:
    """剔除 ASR 中所有 [...] 及其内容，如 [0.00]、[S01]、[11.69] 等。"""
    if not isinstance(text, str) or not text:
        return text
    cleaned = re.sub(ASR_BRACKET_PATTERN, "", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def remove_think(text: str) -> str:
    if not isinstance(text, str):
        return text
    return re.sub(THINK_PATTERN, "", text).strip()


def extract_final_caption(raw: str) -> str:
    """
    从 API 返回的 content 中只取出「润色后的 caption」。
    若包含 <|channel|>final<|message|>，则只取该标签后的内容；否则去掉所有 <|xxx|> 标签后返回。
    """
    if not isinstance(raw, str):
        return ""
    txt = raw.strip()
    # 1) 优先：取 <|channel|>final<|message|> 之后的整段
    m = CHANNEL_FINAL_PATTERN.search(txt)
    if m:
        txt = m.group(1)
    else:
        # 2) 无 final 时：去掉所有 <|xxx|> 标签（可能混入 analysis 等），保留正文
        txt = re.sub(TAG_PATTERN, "", txt)
    # 去掉首尾空白及末尾可能残留的标签
    txt = re.sub(TAG_PATTERN, "", txt).strip()
    return txt


# ===== Prompt =====
REFINE_SYSTEM_PROMPT = """你是一个视频描述润色助手。你会收到一段视频的 caption（可能已经根据 ASR 对其中引用的说话内容做了替换或删减）、对话列表 dialog、以及 ASR 转写 asr。

你的任务：在**不改变事实、不增删信息**的前提下，对 caption 做**最小限度**的润色，使得：
1. 语句通顺、逻辑连贯；
2. 若 caption 中某些原本引用对话的地方被改成了空引号 "" 或前后文不连贯（例如因为该句对话已被删除），请仅对前后句做最少修改，使该段描述仍然读起来自然、有逻辑；
3. 不要重写整段，不要添加新的描述或解释，只做必要的衔接与语序调整。

**输出格式**：你必须且仅输出润色后的完整 caption 正文，不要输出任何分析、思考过程、标签（如 <|channel|>、<|message|> 等）、解释或标题。直接以 caption 的第一句话开头，以最后一句话结束。"""


def build_refine_user_prompt(caption: str, dialog: list, asr: str) -> str:
    dialog_str = json.dumps(dialog, ensure_ascii=False, indent=2)
    return f"""请对以下 caption 做最小限度润色，保证通顺有逻辑。若存在被删除的对话（引号内为空），请微调上下文使段落连贯。只输出润色后的 caption，不要其它内容。

**【Caption】（待润色）**
{caption}

**【Dialog】（对话列表，供参考）**
{dialog_str}

**【ASR】（转写原文，供参考）**
{asr}

**【要求】** 仅输出润色后的 caption 全文。禁止输出分析、思考、或任何 <|...|> 类标签，直接以 caption 正文开头并结尾。"""


async def call_gpt_oss_async(
    messages: list,
    session: aiohttp.ClientSession,
    semaphore: Optional[asyncio.Semaphore],
    api_retries: int = DEFAULT_API_RETRIES,
) -> str:
    """异步调用 GPT-OSS Chat API。semaphore 为 None 时不限流（无限并发）；否则由 semaphore 限流。失败时按 api_retries 重试+退避。"""
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {INF_API_KEY}",
    }
    payload = {
        "model": INF_MODEL,
        "messages": messages,
        "temperature": EVAL_TEMPERATURE,
        "top_k": EVAL_TOP_K,
        "top_p": EVAL_TOP_P,
        "max_tokens": 8192,
    }
    last_error = None

    async def _do_request():
        for attempt in range(api_retries):
            try:
                timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)
                async with session.post(
                    CHAT_COMPLETIONS_URL,
                    headers=headers,
                    json=payload,
                    timeout=timeout,
                ) as resp:
                    if resp.status != 200:
                        text = await resp.text()
                        raise RuntimeError(f"HTTP {resp.status}: {text[:500]}")
                    data = await resp.json()
                    content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
                    if not isinstance(content, str):
                        raise ValueError("无有效 content 字符串")
                    return content
            except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError, ValueError) as e:
                last_error = e
                if attempt < api_retries - 1:
                    err = str(e).lower()
                    if any(k in err for k in ("rate", "429", "quota")):
                        wait_s = 10
                    elif any(k in err for k in ("timeout", "overload", "503", "502")):
                        wait_s = 5
                    else:
                        wait_s = 3
                    await asyncio.sleep(wait_s)
        raise RuntimeError(f"API 调用失败（已重试 {api_retries} 次）: {last_error}") from last_error

    if semaphore is not None:
        async with semaphore:
            return await _do_request()
    return await _do_request()


def _postprocess_refined(raw: str) -> str:
    """解析 API 返回：先提取 final 消息（若有 channel 标签），再去 think、代码块，得到纯 caption。"""
    refined = extract_final_caption(raw)
    refined = remove_think(refined).strip()
    if refined.startswith("```"):
        refined = re.sub(r"^```\w*\n?", "", refined)
        refined = re.sub(r"\n?```\s*$", "", refined)
        refined = refined.strip()
    return refined


async def refine_caption_async(
    caption: str,
    dialog: list,
    asr: str,
    session: aiohttp.ClientSession,
    semaphore: Optional[asyncio.Semaphore],
    api_retries: int = DEFAULT_API_RETRIES,
) -> str:
    """异步：调用 GPT 润色 caption，返回润色后的 caption。semaphore 为 None 时无限并发。"""
    user_content = build_refine_user_prompt(caption, dialog, asr)
    messages = [
        {"role": "system", "content": REFINE_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    raw = await call_gpt_oss_async(messages, session, semaphore, api_retries)
    return _postprocess_refined(raw)


def prepare_item_asr(
    item: dict,
    min_match_len: int = 2,
    skip_asr: bool = False,
    always_gpt: bool = False,
) -> Tuple[dict, Dict, bool, str, list, str, str]:
    """
    仅做 ASR 阶段，不调 GPT。
    兼容数据格式：无 caption 时用 solution 作为待润色文本（如 ov3v2_filtered_video_exists-mtd.jsonl）。
    返回: (item_after_asr, detail_log, need_gpt, caption_after_asr, dialog, asr, caption_orig)
    """
    # 兼容仅有 solution、无 caption 的格式：用 solution 作为待润色内容
    caption_orig = (item.get("caption") or item.get("solution") or "").strip()
    detail_log = {
        "video_path": item.get("videos", [None])[0] if "videos" in item else item.get("video_path"),
        "caption_original": caption_orig,
        "asr_replaced": False,
        "gpt_refined": False,
        "caption_final": "",
        "error": None,
    }
    dialog = item.get("dialog", [])
    asr = strip_asr_brackets((item.get("asr") or "").strip())

    if not caption_orig:
        detail_log["caption_final"] = caption_orig
        detail_log["error"] = "missing_caption"
        return dict(item), detail_log, False, caption_orig, dialog, asr, caption_orig

    if skip_asr:
        caption_after_asr = caption_orig
        item_after_asr = dict(item)
    else:
        # fix_caption_with_asr 依赖 item["caption"]，传入带 caption 的副本
        item_for_asr = dict(item)
        item_for_asr["caption"] = caption_orig
        new_item_asr, asr_detail = asr_process_item(item_for_asr, min_match_len)
        caption_after_asr = (new_item_asr.get("caption") or caption_orig).strip()
        detail_log["asr_replaced"] = asr_detail.get("stats", {}).get("caption_modified", False)
        if detail_log["asr_replaced"]:
            item_after_asr = dict(item)
            item_after_asr["caption"] = caption_after_asr
        else:
            item_after_asr = dict(item)

    need_gpt = always_gpt or detail_log["asr_replaced"]
    detail_log["caption_final"] = caption_after_asr
    return item_after_asr, detail_log, need_gpt, caption_after_asr, dialog, asr, caption_orig


def process_one_item_sync(
    item: dict,
    min_match_len: int = 2,
    skip_asr: bool = False,
    always_gpt: bool = False,
    api_retries: int = DEFAULT_API_RETRIES,
    task_retries: int = DEFAULT_TASK_RETRIES,
) -> Tuple[dict, Dict]:
    """
    同步处理单条（先 ASR，再调 GPT）。保留用于单条或非并发场景，支持 API/任务级重试。
    返回: (new_item, detail_log)
    """
    item_after_asr, detail_log, need_gpt, caption_after_asr, dialog, asr, caption_orig = prepare_item_asr(
        item, min_match_len, skip_asr, always_gpt
    )
    if not need_gpt:
        new_item = dict(item_after_asr)
        new_item["caption"] = caption_after_asr
        if detail_log["asr_replaced"] and "caption_original" not in new_item:
            new_item["caption_original"] = caption_orig
        return new_item, detail_log
    last_err = None
    for task_attempt in range(task_retries):
        try:
            refined = asyncio.run(
                _refine_one_sync(caption_after_asr, dialog, asr, api_retries)
            )
            if refined:
                detail_log["caption_final"] = refined
                detail_log["gpt_refined"] = True
                new_item = dict(item_after_asr)
                new_item["caption"] = refined
                if "caption_original" not in new_item:
                    new_item["caption_original"] = caption_orig
                return new_item, detail_log
        except Exception as e:
            last_err = e
            if task_attempt < task_retries - 1:
                time.sleep(2 + task_attempt)
    detail_log["error"] = str(last_err)
    detail_log["caption_final"] = caption_after_asr
    new_item = dict(item_after_asr)
    new_item["caption"] = caption_after_asr
    return new_item, detail_log


async def _refine_one_sync(caption: str, dialog: list, asr: str, api_retries: int = DEFAULT_API_RETRIES) -> str:
    """单次异步润色（用于 sync 包装）。"""
    async with aiohttp.ClientSession() as session:
        return await refine_caption_async(caption, dialog, asr, session, None, api_retries)


async def run_concurrent(
    data_list: List[dict],
    min_match_len: int,
    skip_asr: bool,
    always_gpt: bool,
    max_workers: int,
    api_retries: int = DEFAULT_API_RETRIES,
    task_retries: int = DEFAULT_TASK_RETRIES,
) -> Tuple[List[dict], List[Dict], Dict]:
    """
    异步并发：先对所有条做 ASR 准备，再对需要 GPT 的条并发调用 API，最后按顺序合并结果。
    返回: (results, detail_logs, stats)
    """
    stats = {"total": len(data_list), "asr_replaced": 0, "gpt_refined": 0, "errors": 0}
    # Phase 1: 同步 ASR 准备（快）
    prepared: List[Tuple[int, dict, Dict, str, list, str, str]] = []
    need_gpt_tuples: List[Tuple[int, dict, Dict, str, list, str, str]] = []
    for idx, item in enumerate(tqdm(data_list, desc="ASR 准备", unit="条", leave=True)):
        item_after_asr, detail_log, need_gpt, caption_after_asr, dialog, asr, caption_orig = prepare_item_asr(
            item, min_match_len, skip_asr, always_gpt
        )
        if detail_log.get("asr_replaced"):
            stats["asr_replaced"] += 1
        prepared.append((idx, item_after_asr, detail_log, caption_after_asr, dialog, asr, caption_orig))
        if need_gpt:
            need_gpt_tuples.append((idx, item_after_asr, detail_log, caption_after_asr, dialog, asr, caption_orig))

    concurrency_desc = "无限" if max_workers <= 0 else str(max_workers)
    print(f"  ASR 准备完成，需 GPT 润色 {len(need_gpt_tuples)} 条，并发：{concurrency_desc} …", flush=True)
    semaphore = asyncio.Semaphore(max_workers) if max_workers > 0 else None
    gpt_results_by_idx: Dict[int, str] = {}
    gpt_errors_by_idx: Dict[int, str] = {}

    pbar = tqdm(total=len(need_gpt_tuples), desc="GPT 润色", unit="条", leave=True)

    async def do_one(idx: int, item_after_asr: dict, detail_log: dict, cap: str, dlg: list, asr_t: str, cap_orig: str) -> None:
        last_err = None
        for task_attempt in range(task_retries):
            try:
                refined = await refine_caption_async(cap, dlg, asr_t, session, semaphore, api_retries)
                if refined:
                    gpt_results_by_idx[idx] = refined
                    detail_log["gpt_refined"] = True
                    detail_log["caption_final"] = refined
                else:
                    detail_log["caption_final"] = cap
                pbar.update(1)
                return
            except Exception as e:
                last_err = e
                if task_attempt < task_retries - 1:
                    await asyncio.sleep(2 + task_attempt)
        gpt_errors_by_idx[idx] = str(last_err)
        detail_log["error"] = str(last_err)
        detail_log["caption_final"] = cap
        pbar.update(1)

    async with aiohttp.ClientSession() as session:
        tasks = [
            do_one(idx, item_after_asr, detail_log, cap, dlg, asr_t, cap_orig)
            for idx, item_after_asr, detail_log, cap, dlg, asr_t, cap_orig in need_gpt_tuples
        ]
        await asyncio.gather(*tasks)
    pbar.close()

    stats["gpt_refined"] = len(gpt_results_by_idx)
    stats["errors"] = len(gpt_errors_by_idx)
    # 按顺序组装 results 和 detail_logs
    results = [None] * len(data_list)
    detail_logs = [None] * len(data_list)
    for idx, item_after_asr, detail_log, caption_after_asr, _dg, _ar, caption_orig in prepared:
        detail_log["index"] = idx
        detail_logs[idx] = detail_log
        refined = gpt_results_by_idx.get(idx)
        if refined is not None:
            new_item = dict(item_after_asr)
            new_item["caption"] = refined
            if "caption_original" not in new_item:
                new_item["caption_original"] = caption_orig
            results[idx] = new_item
        else:
            new_item = dict(item_after_asr)
            new_item["caption"] = detail_log["caption_final"]
            if detail_log["asr_replaced"] and "caption_original" not in new_item:
                new_item["caption_original"] = caption_orig
            results[idx] = new_item
    return results, detail_logs, stats


def main():
    parser = argparse.ArgumentParser(
        description="ASR 替换 + GPT 润色：修正 caption 并保证通顺（输入 caption/dialog/asr，输出新 caption）"
    )
    parser.add_argument("--input", required=True, help="输入 JSONL 文件路径")
    parser.add_argument("--output", required=True, help="输出 JSONL 文件路径")
    parser.add_argument("--min-match-len", type=int, default=2, help="ASR 锚点最小匹配长度（默认 2）")
    parser.add_argument("--skip-asr", action="store_true", help="跳过 ASR 替换，仅用 GPT 润色原始 caption")
    parser.add_argument("--always-gpt", action="store_true", default=True, help="对所有条调用 GPT 润色（默认开启）")
    parser.add_argument("--no-always-gpt", action="store_true", dest="no_always_gpt", help="仅当 ASR 替换导致修改时才润色，不润色未修改的条")
    parser.add_argument("--max-workers", type=int, default=0, help="GPT 并发数，0 表示无限并发（默认 0）")
    parser.add_argument("--no-concurrent", action="store_true", help="关闭并发，逐条同步调用 GPT")
    parser.add_argument("--api-retries", type=int, default=DEFAULT_API_RETRIES, help=f"单次 API 请求失败后的重试次数（默认 {DEFAULT_API_RETRIES}）")
    parser.add_argument("--task-retries", type=int, default=DEFAULT_TASK_RETRIES, help=f"单条任务失败后的整体重试次数（默认 {DEFAULT_TASK_RETRIES}）")
    parser.add_argument("--detail-output", help="可选：详细日志 JSON 路径（仅记录有 ASR 或 GPT 改动的条目）")
    args = parser.parse_args()
    # 默认对所有条润色；加 --no-always-gpt 则仅当 ASR 修改后才润色
    always_gpt = args.always_gpt and not getattr(args, "no_always_gpt", False)

    if not os.path.exists(args.input):
        print(f"❌ 输入文件不存在: {args.input}")
        sys.exit(1)

    print(f"📂 加载: {args.input}")
    data_list = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    data_list.append(json.loads(line))
                except json.JSONDecodeError as e:
                    print(f"⚠️ 第 {line_num} 行 JSON 解析失败: {e}")
                    continue
    print(f"✅ 共 {len(data_list)} 条")
    print(f"🔄 重试: API 单次请求 {args.api_retries} 次，单条任务 {args.task_retries} 次", flush=True)

    if args.no_concurrent:
        print("🔄 顺序处理（--no-concurrent）…", flush=True)
        results = []
        detail_logs = []
        stats = {"total": len(data_list), "asr_replaced": 0, "gpt_refined": 0, "errors": 0}
        for idx, item in enumerate(tqdm(data_list, desc="处理进度", unit="条", leave=True)):
            new_item, detail_log = process_one_item_sync(
                item,
                min_match_len=args.min_match_len,
                skip_asr=args.skip_asr,
                always_gpt=always_gpt,
                api_retries=args.api_retries,
                task_retries=args.task_retries,
            )
            detail_log["index"] = idx
            results.append(new_item)
            detail_logs.append(detail_log)
            if detail_log.get("asr_replaced"):
                stats["asr_replaced"] += 1
            if detail_log.get("gpt_refined"):
                stats["gpt_refined"] += 1
            if detail_log.get("error"):
                stats["errors"] += 1
    else:
        max_workers = args.max_workers  # 0 = 无限并发
        print(f"🔄 异步并发处理（max_workers={'无限' if max_workers <= 0 else max_workers}）…", flush=True)
        results, detail_logs, stats = asyncio.run(
            run_concurrent(
                data_list,
                min_match_len=args.min_match_len,
                skip_asr=args.skip_asr,
                always_gpt=always_gpt,
                max_workers=max_workers,
                api_retries=args.api_retries,
                task_retries=args.task_retries,
            )
        )
        print("  GPT 并发调用完成。", flush=True)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"💾 已写入: {args.output}")

    print("\n" + "=" * 50)
    print("📊 统计:")
    print(f"  总条数: {stats['total']}")
    print(f"  ASR 替换导致修改: {stats['asr_replaced']}")
    print(f"  GPT 润色: {stats['gpt_refined']}")
    print(f"  错误数: {stats['errors']}")
    print("=" * 50)

    if args.detail_output:
        need_log = [log for log in detail_logs if log.get("asr_replaced") or log.get("gpt_refined")]
        with open(args.detail_output, "w", encoding="utf-8") as f:
            json.dump({"summary": stats, "details": need_log}, f, ensure_ascii=False, indent=2)
        print(f"📝 详细日志: {args.detail_output}（{len(need_log)} 条）")

    print("✅ 完成")


if __name__ == "__main__":
    main()
