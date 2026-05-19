#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于 OSS Chat Completions 兼容接口的事件抽取脚本（caption -> events）

本脚本源自 utils/event.py ，但将原本依赖 OpenAI SDK 的调用方式
改为直接使用与 core/eval-gpt-oss.py 相同的 **RESTful OSS 接口**。
其余 I/O、提示词、并发逻辑保持一致，方便在不同推理端点间切换。

使用示例：
    python /inspire/ssd/project/video-generation/public/luoyinze/omni-eval-multitalk/utlis/event-oss.py --in /inspire/ssd/project/video-generation/public/luoyinze/omni-eval-multitalk/data/cartoon-ov3v3.jsonl --out /inspire/ssd/project/video-generation/public/luoyinze/omni-eval-multitalk/data/cartoon-ov3v2_with_events.jsonl


环境变量（与 eval-gpt-oss.py 保持一致）：
- INF_API_KEY  : 必填，Bearer token
- INF_API_BASE : 选填，默认 https://dckhjkhmh59ecakqkjjpjdge9mbadbbe.openapi-qb-ai.sii.edu.cn/v1
- INF_MODEL    : 选填，默认 "default"
- 其余采样控制：EVAL_TEMPERATURE / EVAL_TOP_P / EVAL_TOP_K

依赖：
- pip install aiohttp tqdm
"""

import os
import re
import sys
import json
import time
import random
import asyncio
import argparse
from typing import Any, Dict, List, Optional

import unicodedata
import aiohttp

# 可选进度条
try:
    from tqdm import tqdm  # type: ignore
except Exception:
    tqdm = None  # 兼容无 tqdm 的环境

# ======================================================================
#  与 plugin.py 相同的多端点负载均衡配置
# ======================================================================
# 已移除不可用端点 98qqgohodcpgcqbgmqbhbqmokacdjhce（连接失败）
BASE_URLS_WITH_WEIGHTS = [
    ("https://98qqgohodcpgcqbgmqbhbqmokacdjhce.openapi-qb.sii.edu.cn/v1", 2),
    ("https://dckhjkhmh59ecakqkjjpjdge9mbadbbe.openapi-qb-ai.sii.edu.cn/v1", 2),
]

API_KEY = "m9/aCBFAy4sHzMD27018GKgHqCunpP+UtZawVRGg1O4="
BASE_URLS = [url for url, _ in BASE_URLS_WITH_WEIGHTS]

# 向后兼容的环境变量配置（与 extract-dialogues 对齐）
INF_API_KEY = os.getenv("INF_API_KEY", API_KEY)
INF_API_BASE = os.getenv("INF_API_BASE", "")  # 若设置则优先用单端点，与 extract-dialogues 一致
INF_MODEL = os.getenv("INF_MODEL", "default")
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "300"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "5"))
EVAL_TEMPERATURE = float(os.getenv("EVAL_TEMPERATURE", "0"))
EVAL_TOP_P = float(os.getenv("EVAL_TOP_P", "1"))
EVAL_TOP_K = int(os.getenv("EVAL_TOP_K", "1"))
# 与 extract-dialogues 一致：自签名证书时可设 INF_SSL_VERIFY=0
SSL_VERIFY = os.getenv("INF_SSL_VERIFY", "1").strip().lower() not in ("0", "false", "no")

# ======================================================================
#  其余配置（沿用旧版）
# ======================================================================
DEFAULT_MODEL = INF_MODEL  # 仅为向后兼容保留
FLUSH_INTERVAL_DEFAULT = int(os.getenv("FLUSH_INTERVAL", "20"))

# =========================
# I/O 工具
# =========================

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8-sig") as f:
        for ln, line in enumerate(f, 1):
            s = line.strip()
            if not s or s.startswith("//"):
                continue
            try:
                rows.append(json.loads(s))
            except Exception as e:
                print(f"[WARN] 第 {ln} 行 JSON 解析失败: {e}")
    return rows


def append_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as w:
        for r in rows:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")


def normalize_path(p: Optional[str]) -> Optional[str]:
    if isinstance(p, str) and p.strip():
        try:
            return os.path.abspath(p.strip())
        except Exception:
            return p.strip()
    return None

# =========================
# 提示词（保持不变）
# =========================
PROMPT_SYSTEM = """
**Role:** You are an expert assistant specializing in fine-grained audio-visual content analysis. Your goal is to deconstruct dense video captions into structured, comprehensive, and non-redundant atomic key points.

**Objective:** Transform the provided video description into a list of independent key points that maximize the reconstruction of the original narrative while maintaining absolute precision.

**Core Requirements:**

- **Atomicity:** Each key point must represent a single, discrete event, action, or detail. Avoid compound sentences.
- **Exclusivity:** Ensure there is no information overlap or redundancy between key points.
- **Comprehensiveness:** The final list must capture all critical visual and auditory details from the source text to allow for full reconstruction.
- **Fidelity:** Maintain the highest level of descriptive accuracy without adding hallucinated details.

**Constraint & Language Rules:**

1. **Language Consistency:** The output language must match the language of the input description.
2. **Verbatim Content:** Dialogue, subtitles, or voiceovers provided in the source text must be preserved **exactly as written** in the original language. Do not translate or paraphrase spoken content.

**Output Format:** Present the results as a clean, numbered list of independent points.
"""

USER_PROMPT_TEMPLATE = """
Extract all key information from the following video description and output an "events" list. You must cover the following categories:

1. **Scene/Environment:** Location, background, weather, lighting, and overall atmosphere.
2. **Character Appearance:** Physical features, clothing, hairstyle, and facial expressions.
3. **Actions/Events:** Movements, behaviors, or specific actions of people or objects.
4. **Dialogue/Audio:** Spoken lines (specify who said what to whom), narration, background music, and sound effects.
5. **Objects/Props:** Significant items, text logos, on-screen subtitles, and signs.

**Extraction Rules:**

* **Language Constraint:** Every event sentence MUST be written in the same language as the input description (i.e., the original pred language). Do NOT translate.
* **Mixed-language Handling:** If the input description contains multiple languages, keep each extracted event in the language used in the corresponding part of the description.
* **Structure:** Each piece of information must be expressed as a single, concise, and complete sentence, preferably using the "Subject-Verb-Object/Complement" structure.
* **Explicit Subjects:** Every event must have a clear subject. Use specific identifiers or names as mentioned in the description to ensure clarity.
* **Detail Retention:** Preserve critical details (colors, quantities, positions, etc.) while omitting unnecessary fluff.
* **Sequential Order:** List the information in the order it appears in the description.

**Video Description:**
{caption}

**Output Requirement:**
Output **only** a JSON object. Do not include any introductory or concluding text.


{{
  "events": [
    "Event 1",
    "Event 2",
    ...
  ]
}}


"""

# =========================
#  OSS Chat 异步调用封装（支持多端点负载均衡）
# =========================

def select_base_url() -> str:
    """根据权重随机选择一个 base_url"""
    weights = [w for _, w in BASE_URLS_WITH_WEIGHTS]
    urls = [url for url, _ in BASE_URLS_WITH_WEIGHTS]
    return random.choices(urls, weights=weights, k=1)[0]


async def call_oss_chat(session: aiohttp.ClientSession, messages: List[Dict[str, str]]) -> str:
    """异步调用 OSS /v1/chat/completions 端点，支持多端点负载均衡，返回 content 字符串"""
    if not INF_API_KEY:
        raise RuntimeError("未设置 INF_API_KEY 环境变量")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {INF_API_KEY}",
    }

    payload = {
        "model": INF_MODEL,
        "messages": messages,
        "temperature": EVAL_TEMPERATURE,
        "top_p": EVAL_TOP_P,
        "top_k": EVAL_TOP_K,
    }

    last_err: Optional[Exception] = None
    for attempt in range(MAX_RETRIES):
        # 与 extract-dialogues 一致：若设置了 INF_API_BASE 则固定用该单端点，否则多端点负载均衡
        if INF_API_BASE and INF_API_BASE.strip():
            base_url = INF_API_BASE.strip().rstrip("/")
        else:
            base_url = select_base_url()
        chat_url = f"{base_url.rstrip('/')}/chat/completions"

        try:
            timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)
            async with session.post(
                chat_url,
                headers=headers,
                json=payload,
                timeout=timeout,
            ) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    raise RuntimeError(f"HTTP {resp.status}: {text[:200]}")

                data = await resp.json()
                content = (
                    data.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                )
                if not isinstance(content, str):
                    raise ValueError("无有效 content 字符串")
                return content.strip()
        except Exception as e:
            last_err = e
            if attempt < MAX_RETRIES - 1:
                err_low = str(e).lower()
                wait_s = 5 if any(k in err_low for k in ("rate", "timeout", "overload", "503")) else 10
                print(f"[API Error] 端点 {base_url} 失败: {e} -> 重试 {attempt+1}/{MAX_RETRIES}，等待 {wait_s}s")
                await asyncio.sleep(wait_s)
            else:
                raise RuntimeError(f"OSS Chat 调用失败（已尝试 {MAX_RETRIES} 次）：{e}") from e

    # 理论上到不了这里
    raise RuntimeError(f"OSS Chat 调用失败（未知原因）：{last_err}")


async def call_extract_events(session: aiohttp.ClientSession, caption: str) -> str:
    """异步封装具体抽取事件的调用逻辑，返回原始字符串响应"""
    sys_msg = {"role": "system", "content": PROMPT_SYSTEM}
    user_msg = {"role": "user", "content": USER_PROMPT_TEMPLATE.format(caption=caption.strip())}
    return await call_oss_chat(session, [sys_msg, user_msg])

# =========================
# 解析与清洗（与旧版保持一致）
# =========================
_BULLET_RE = re.compile(r"^\s*(?:[-*•\u2022]|\d+[\.\)）]|[a-zA-Z][\.\)）])\s+")
_CODE_FENCE_RE = re.compile(r"^```[a-zA-Z0-9]*\s*|\s*```$")

def _clean_list(lines: List[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for ln in lines:
        t = _CODE_FENCE_RE.sub("", ln or "").strip()
        t = _BULLET_RE.sub("", t).strip()
        if not t:
            continue
        if len(t) > 120:
            t = t[:120].rstrip("，。；,; ") + "..."
        if t not in seen:
            out.append(t)
            seen.add(t)
    return out


def parse_extractions(raw: str) -> Dict[str, List[str]]:
    if not raw:
        return {"events": []}

    s = raw.strip()
    # 去掉一些常见的 channel 标记，避免干扰 JSON 截取
    s = re.sub(r"<\|[^>]+\|>", "", s)

    # 优先从文本中截取最外层 JSON（第一个 { 到最后一个 }）
    first = s.find("{")
    last = s.rfind("}")
    if first != -1 and last != -1 and first < last:
        s_json = s[first:last+1]
    else:
        s_json = ""

    # 兜底：用正则再尝试一次（可能存在多段文本）
    if not s_json:
        json_match = re.search(r"\{[\s\S]*\}", s)
        if json_match:
            s_json = json_match.group(0)

    # 如果仍然没有 JSON，按行清洗（兼容模型输出列表）
    if not s_json:
        lines = [ln.rstrip() for ln in raw.splitlines()]
        return {"events": _clean_list(lines)}

    # 解析 JSON
    try:
        obj = json.loads(s_json)
        events = obj.get("events", []) if isinstance(obj, dict) else []
        if not isinstance(events, list):
            events = []
        return {"events": _clean_list([str(x) for x in events])}
    except Exception:
        # 解析失败则按行处理
        lines = [ln.rstrip() for ln in raw.splitlines()]
        return {"events": _clean_list(lines)}

# =========================
# 一些辅助字段提取
# =========================


def pick_caption(obj: Dict[str, Any]) -> Optional[str]:
    # 优先读取 solution 字段（新格式）
    for k in ("solution", "ground_truth", "caption", "text", "answer", "desc", "description", "gt", "ground_truth_cn", "ground_truth_en"):
        v = obj.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def pick_video_path(obj: Dict[str, Any]) -> Optional[str]:
    # 优先读取 videos 字段（新格式）
    for k in ("videos", "video_path", "video", "id", "file_url"):
        v = obj.get(k)
        if v:
            # 处理列表格式：取第一个元素
            if isinstance(v, list):
                if not v:  # 空列表
                    continue
                v = v[0]
            
            # 处理字符串格式
            if isinstance(v, str) and v.strip():
                # 移除可能的 file:// 前缀
                v = v.strip()
                if v.startswith("file://"):
                    v = v[7:]
                return v
    return None


def key_from_input(obj: Dict[str, Any]) -> Optional[str]:
    v = pick_video_path(obj)
    if not v:
        return None
    return normalize_path(v) or v


def key_from_output(obj: Dict[str, Any]) -> Optional[str]:
    # 优先读取 videos 字段（新格式），其次 video_path
    for k in ("videos", "video_path"):
        v = obj.get(k)
        if v:
            # 处理列表格式：取第一个元素
            if isinstance(v, list):
                if not v:  # 空列表
                    continue
                v = v[0]
            
            # 处理字符串格式
            if isinstance(v, str) and v.strip():
                return normalize_path(v) or v
    return None

# =========================
# 主流程（异步版本）
# =========================

async def main_async():
    ap = argparse.ArgumentParser(description="基于 OSS Chat Completions 的事件抽取脚本（caption -> events）")
    ap.add_argument("--in", dest="inp", type=str, default="/inspire/ssd/project/video-generation/public/luoyinze/omni-eval-multitalk/data/ov3v2_filtered_video_exists-mtd-refined-pred_dialogues_tmp.json", help="输入 JSONL（含 video_path + 描述）")
    ap.add_argument("--out", type=str, default="/inspire/ssd/project/video-generation/public/luoyinze/omni-eval-multitalk/data/ov3v2_filtered_video_exists-mtd-refined-final2.jsonl", help="输出 JSONL")
    ap.add_argument("--workers", type=int, default=32, help="并发数（过大易触发 Cannot assign requested address/限流，建议 4～16）")
    ap.add_argument("--min-events", type=int, default=1, help="最少事件数（不足仍按返回写出）")
    ap.add_argument("--max-events", type=int, default=80, help="最多事件数（超出则截断）")
    ap.add_argument("--flush-interval", type=int, default=FLUSH_INTERVAL_DEFAULT, help="每多少条结果追加写盘一次")
    ap.add_argument("--resume", action="store_true", default=True, help="开启断点续跑")
    ap.add_argument("--redo-failed", action="store_true", default=False, help="是否重做已失败样本")
    args = ap.parse_args()

    rows_in = load_jsonl(args.inp)
    print(f"✅ 加载输入：{len(rows_in)} 行")

    # 断点相关
    out_abs = os.path.abspath(args.out)
    done_keys: set = set()
    if args.resume and os.path.exists(out_abs):
        for r in load_jsonl(out_abs):
            k = key_from_output(r)
            if not k:
                continue
            # 判断是否已完成：没有 _events_error 字段，或者不重做失败的
            has_error = "_events_error" in r
            if not has_error or not args.redo_failed:
                done_keys.add(k)
    print(f"🔁 已存在结果需跳过: {len(done_keys)}")

    rows_todo_with_idx = [(i, r) for i, r in enumerate(rows_in) if key_from_input(r) not in done_keys]
    rows_todo = [r for _, r in rows_todo_with_idx]
    print(f"🚩 待处理样本: {len(rows_todo)}")
    if not rows_todo:
        print("🎉 无需处理，任务结束。")
        return

    buffer: List[Dict[str, Any]] = []
    processed: List[Dict[str, Any]] = []

    bar = tqdm(total=len(rows_todo), dynamic_ncols=True) if tqdm else None
    
    # 使用信号量控制并发（避免过载）
    semaphore = asyncio.Semaphore(args.workers)

    async def handle_one(session: aiohttp.ClientSession, obj: Dict[str, Any], line_index: int) -> Dict[str, Any]:
        async with semaphore:
            vpath = pick_video_path(obj)
            caption = pick_caption(obj)
            # 保留所有原始字段，并加 _line_index 便于与 dialogues 合并
            base: Dict[str, Any] = dict(obj)
            base["_line_index"] = line_index
            # 只添加 events 和 n_events，不修改原有字段
            base.update({"events": [], "n_events": 0})

            if not vpath or not caption:
                base.update({"_events_error": "缺少视频路径或描述文本"})
                return base

            # 若最终落到 events 字段里仍出现不合规标记（例如包含 '<'），则需要重试直到拿到干净的 events
            max_local_tries = int(os.getenv("EVENT_EXTRACT_LOCAL_RETRIES", "3"))
            last_err: Optional[Exception] = None
            for _ in range(max_local_tries):
                try:
                    raw_resp = await call_extract_events(session, caption)
                    parsed = parse_extractions(raw_resp)
                    events = parsed.get("events", [])

                    # 质量门控：events 中只要出现 '<'（常见为 <|channel|> 等），就判定为失败并触发重试
                    # 注意：这里按你的要求是"看最终 events 字段"，而不是看模型原始输出 raw_resp。
                    if any((isinstance(ev, str) and "<" in ev) for ev in events):
                        raise ValueError("events 字段包含 '<' 等不合规内容，需要重试")

                    if args.max_events and len(events) > args.max_events:
                        events = events[: args.max_events]
                    base.update({
                        "events": events,
                        "n_events": len(events),
                    })
                    # 移除可能存在的错误标记
                    base.pop("_events_error", None)
                    return base
                except Exception as e:
                    last_err = e
                    # 小等一下，避免连续击穿限流
                    await asyncio.sleep(1)

            base.update({
                "_events_error": str(last_err) if last_err else "unknown error",
            })
            return base

    effective_base = INF_API_BASE.strip() if (INF_API_BASE and INF_API_BASE.strip()) else BASE_URLS[0]
    print(f"🚀 开始抽取（并发={args.workers}, model={INF_MODEL}）...")
    print(f"   请求 base: {effective_base} (SSL 校验: {'开' if SSL_VERIFY else '关'})")
    # 限制连接池大小，避免过多并发导致「Cannot assign requested address」（本地端口耗尽）
    conn_limit = min(args.workers + 5, 64)
    connector = aiohttp.TCPConnector(limit=conn_limit, limit_per_host=conn_limit, ssl=SSL_VERIFY)
    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        # 创建所有任务（传入在原始输入中的行号以便合并）
        tasks = [handle_one(session, obj, idx) for idx, obj in rows_todo_with_idx]
        
        # 使用 asyncio.as_completed 处理完成的任务
        for coro in asyncio.as_completed(tasks):
            res = await coro
            processed.append(res)
            buffer.append(res)
            if bar:
                bar.update(1)
            if len(buffer) >= args.flush_interval:
                append_jsonl(out_abs, buffer)
                buffer.clear()
    
    if bar:
        bar.close()

    # 写剩余
    if buffer:
        append_jsonl(out_abs, buffer)
    print(f"✅ 全部完成，结果已写出: {out_abs}")

    # 简要统计
    ok = [r for r in processed if "_events_error" not in r and r.get("n_events", 0) > 0]
    failed = [r for r in processed if "_events_error" in r]
    if ok:
        total_ev = sum(r.get("n_events", 0) for r in ok)
        print(f"成功样本: {len(ok)}/{len(processed)} | 失败样本: {len(failed)} | 总事件数: {total_ev} | 平均/样本: {total_ev/max(1,len(ok)):.2f}")
    else:
        print(f"⚠️ 没有成功样本，失败样本: {len(failed)}/{len(processed)}，请检查日志。")


def main():
    """同步入口函数"""
    asyncio.run(main_async())


if __name__ == "__main__":
    main()

