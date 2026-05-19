#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于 OSS Chat Completions 兼容接口的对话抽取脚本（caption -> dialogues）

本脚本采用与 event-oss.py 相同的架构（多端点负载均衡、断点续传、并发控制），
但使用 extract-dialogues.py 的对话提取 prompt，输出为 jsonl 格式。

使用示例：
    python utlis/extract-dialogues-oss.py --in data/input.jsonl --out data/output_with_dialogues.jsonl

环境变量：
- INF_API_KEY  : 必填，Bearer token
- INF_API_BASE : 选填，若设置则固定用该单端点
- INF_MODEL    : 选填，默认 "default"
- INF_SSL_VERIFY: 选填，设为 0 可跳过 SSL 校验（内网调试用）

依赖：
- pip install aiohttp tqdm
"""

import os
import re
import sys
import json
import ast
import random
import asyncio
import argparse
from typing import Any, Dict, List, Optional

import aiohttp

# 可选进度条
try:
    from tqdm import tqdm  # type: ignore
except Exception:
    tqdm = None

# ======================================================================
#  配置（与 event-oss 对齐）
# ======================================================================
BASE_URLS_WITH_WEIGHTS = [
    ("https://dckhjkhmh59ecakqkjjpjdge9mbadbbe.openapi-qb-ai.sii.edu.cn/v1", 2),
]

API_KEY = "m9/aCBFAy4sHzMD27018GKgHqCunpP+UtZawVRGg1O4="
BASE_URLS = [url for url, _ in BASE_URLS_WITH_WEIGHTS]

INF_API_KEY = os.getenv("INF_API_KEY", API_KEY)
INF_API_BASE = os.getenv("INF_API_BASE", "")
INF_MODEL = os.getenv("INF_MODEL", "default")
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "300"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "5"))
EVAL_TEMPERATURE = float(os.getenv("EVAL_TEMPERATURE", "0"))
EVAL_TOP_P = float(os.getenv("EVAL_TOP_P", "1"))
EVAL_TOP_K = int(os.getenv("EVAL_TOP_K", "1"))
SSL_VERIFY = os.getenv("INF_SSL_VERIFY", "1").strip().lower() not in ("0", "false", "no")
FLUSH_INTERVAL_DEFAULT = int(os.getenv("FLUSH_INTERVAL", "20"))

# ======================================================================
#  对话提取 Prompt（来自 extract-dialogues.py）
# ======================================================================
PROMPT_SYSTEM = """你是一个专业的对话提取专家。请从给定的文本中提取所有**实际说出的对话**。

**提取分析步骤：**
1. **第一步 - 整理说话逻辑**：
   - 通读全文，识别所有出现的人物角色
   - 按时间顺序梳理谁在什么时候说了什么
   - 明确每个说话人的在文本中具体描述，抓住人物核心特征
   - 识别同一个人在不同描述中的不同称呼（如"男子"和"他"可能是同一人）

2. **第二步 - 匹配说话人与对话**：
   - 找到明确的说话动词（"说道"、"回答"、"问道"、"喊道"等）
   - 确认说话动词前的主语（说话人），保持原文，不要翻译或改写
   - 提取说话动词后的引号内容或直接引语
   - 确保每条对话都能准确对应到具体的说话人

3. **第三步 - 提取对话**：
   - 只提取有明确说话人的对话
   - 保持原文，不改写
   - 按时间顺序排列

**重要提示：**
- 只提取有明确引号或"说道"、"回答"、"问道"等说话动词的内容
- **特别注意**：不要把"屏幕下方显示字幕"、"此时屏幕下方显示字幕"等字幕描述当作对话
- 必须有明确的说话人+说话动词，或者明确的引号对话
- 同一个人的不同称呼要统一，忠于文本原始描述（如都用"戴眼镜的男子"，不要一会儿"男子"一会儿"他"）

**提取示例：**

✅ 正确示例：
- 穿灰色帽衫的男子说道："你好" → speaker: "穿灰色帽衫的男子", content: "你好"
- 女士回答："是的" → speaker: "女士", content: "是的"
- "太棒了"，他大喊 → 需判断"他"是谁，如果是"戴眼镜的男子"，则speaker: "戴眼镜的男子"
- 字幕显示"公事公办"，男子说道："公办" → speaker: "男子", content: "公办"
- 嘴里发出"哎 哎 哎"的声音 → speaker: 具体的说话人, content: "哎 哎 哎"（拟声词也算）
- 他大声喊道："啊！" → speaker: 具体的说话人（需判断"他"是谁，如果判断不出来则称为男子/女子）, content: "啊！"

❌ 错误示例（不要提取）：
- 此时屏幕下方显示字幕"..." → 这只是字幕描述，不是对话
- 他指向前方似乎在争辩什么 → 没有具体对话内容
- 表情愤慨 → 这是动作描述，不是对话
"""

USER_PROMPT_TEMPLATE = """请仔细区分描述和对话，只提取有明确说话动词或引号的实际对话内容。直接输出JSON结果。

**输出格式（JSON）：**
```json
{{
  "dialogues": [
    {{"speaker": "说话人", "content": "对话内容"}},
    ...
  ],
  "total_count": 对话总数（整数）
}}
```

**输入文本：**
{text}
"""

# =========================
# I/O 工具（与 event-oss 一致）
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
# OSS Chat 调用（与 event-oss 一致）
# =========================

def select_base_url() -> str:
    """根据权重随机选择一个 base_url"""
    weights = [w for _, w in BASE_URLS_WITH_WEIGHTS]
    urls = [url for url, _ in BASE_URLS_WITH_WEIGHTS]
    return random.choices(urls, weights=weights, k=1)[0]


async def call_oss_chat(session: aiohttp.ClientSession, messages: List[Dict[str, str]]) -> str:
    """异步调用 OSS /v1/chat/completions，支持多端点负载均衡"""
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
        "max_tokens": 8192,
    }

    last_err: Optional[Exception] = None
    for attempt in range(MAX_RETRIES):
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
                wait_s = 5 if any(k in err_low for k in ("rate", "timeout", "overload", "503", "assign")) else 3
                print(f"[API Error] {e} -> 重试 {attempt+1}/{MAX_RETRIES}，等待 {wait_s}s")
                await asyncio.sleep(wait_s)
            else:
                raise RuntimeError(f"OSS Chat 调用失败（已尝试 {MAX_RETRIES} 次）：{e}") from e

    raise RuntimeError(f"OSS Chat 调用失败（未知原因）：{last_err}")


async def call_extract_dialogues(session: aiohttp.ClientSession, text: str) -> str:
    """异步封装对话提取调用"""
    sys_msg = {"role": "system", "content": PROMPT_SYSTEM}
    user_msg = {"role": "user", "content": USER_PROMPT_TEMPLATE.format(text=text.strip())}
    return await call_oss_chat(session, [sys_msg, user_msg])

# =========================
# JSON 解析（来自 extract-dialogues，稍作简化）
# =========================

def safe_json_loads(s: str) -> Optional[Dict[str, Any]]:
    """安全解析 JSON，支持多种格式"""
    if not isinstance(s, str) or not s.strip():
        return None

    txt = s.strip()
    # 移除常见标记
    txt = re.sub(r"<\|[^|]+\|>", "", txt)
    txt = re.sub(r"<think>[\s\S]*?</think>", "", txt, flags=re.IGNORECASE)

    # 提取 ```json 块
    json_match = re.search(r"```json\s*\n(.*?)\n```", txt, re.DOTALL)
    if json_match:
        txt = json_match.group(1)
    else:
        code_match = re.search(r"```\s*\n?(.*?)\n?```", txt, re.DOTALL)
        if code_match:
            txt = code_match.group(1)

    # 提取第一个 { 到最后一个 }
    first = txt.find("{")
    last = txt.rfind("}")
    if 0 <= first < last:
        txt_candidate = txt[first: last + 1]
    else:
        txt_candidate = txt

    # 尝试多种解析
    for variant in (txt_candidate, txt, s):
        if not variant or not variant.strip():
            continue
        try:
            result = json.loads(variant)
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            pass
        try:
            result = ast.literal_eval(variant)
            if isinstance(result, dict):
                return result
        except (ValueError, SyntaxError):
            pass

    return None


def parse_dialogues(raw: str) -> Dict[str, Any]:
    """解析对话提取结果"""
    result = safe_json_loads(raw)
    if not result:
        return {"dialogues": [], "total_count": 0}

    dialogues = result.get("dialogues", [])
    if not isinstance(dialogues, list):
        dialogues = []

    total_count = result.get("total_count")
    if total_count is None or not isinstance(total_count, int):
        total_count = len(dialogues)

    return {"dialogues": dialogues, "total_count": total_count}

# =========================
# 字段提取（与 event-oss 一致）
# =========================

def pick_caption(obj: Dict[str, Any]) -> Optional[str]:
    for k in ("solution", "ground_truth", "caption", "text", "answer", "desc", "description", "gt", "ground_truth_cn", "ground_truth_en"):
        v = obj.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def pick_video_path(obj: Dict[str, Any]) -> Optional[str]:
    for k in ("videos", "video_path", "video", "id", "file_url"):
        v = obj.get(k)
        if v:
            if isinstance(v, list):
                if not v:
                    continue
                v = v[0]
            if isinstance(v, str) and v.strip():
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
    for k in ("videos", "video_path"):
        v = obj.get(k)
        if v:
            if isinstance(v, list):
                if not v:
                    continue
                v = v[0]
            if isinstance(v, str) and v.strip():
                return normalize_path(v) or v
    return None

# =========================
# 主流程（与 event-oss 架构一致）
# =========================

async def main_async():
    ap = argparse.ArgumentParser(description="基于 OSS 的对话抽取脚本（caption -> dialogues）")
    ap.add_argument("--in", dest="inp", type=str, required=True, help="输入 JSONL（含描述文本）")
    ap.add_argument("--out", type=str, required=True, help="输出 JSONL")
    ap.add_argument("--workers", type=int, default=16, help="并发数（建议 4～16）")
    ap.add_argument("--flush-interval", type=int, default=FLUSH_INTERVAL_DEFAULT, help="每多少条结果追加写盘一次")
    ap.add_argument("--resume", action="store_true", default=True, help="开启断点续跑")
    ap.add_argument("--redo-failed", action="store_true", default=False, help="是否重做已失败样本")
    args = ap.parse_args()

    rows_in = load_jsonl(args.inp)
    print(f"✅ 加载输入：{len(rows_in)} 行")

    # 断点续传
    out_abs = os.path.abspath(args.out)
    done_keys: set = set()
    if args.resume and os.path.exists(out_abs):
        for r in load_jsonl(out_abs):
            k = key_from_output(r)
            if not k:
                continue
            has_error = "_dialogues_error" in r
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

    semaphore = asyncio.Semaphore(args.workers)

    async def handle_one(session: aiohttp.ClientSession, obj: Dict[str, Any], line_index: int) -> Dict[str, Any]:
        async with semaphore:
            vpath = pick_video_path(obj)
            text = pick_caption(obj)
            base: Dict[str, Any] = dict(obj)
            base["_line_index"] = line_index
            base.update({"dialogues": [], "n_dialogues": 0})

            if not vpath or not text:
                base.update({"_dialogues_error": "缺少视频路径或描述文本"})
                return base

            max_local_tries = 3
            last_err: Optional[Exception] = None
            for _ in range(max_local_tries):
                try:
                    raw_resp = await call_extract_dialogues(session, text)
                    parsed = parse_dialogues(raw_resp)
                    dialogues = parsed.get("dialogues", [])
                    total_count = parsed.get("total_count", len(dialogues))

                    base.update({
                        "dialogues": dialogues,
                        "n_dialogues": total_count,
                    })
                    base.pop("_dialogues_error", None)
                    return base
                except Exception as e:
                    last_err = e
                    await asyncio.sleep(1)

            base.update({
                "_dialogues_error": str(last_err) if last_err else "unknown error",
            })
            return base

    effective_base = INF_API_BASE.strip() if (INF_API_BASE and INF_API_BASE.strip()) else BASE_URLS[0]
    print(f"🚀 开始抽取（并发={args.workers}, model={INF_MODEL}）...")
    print(f"   请求 base: {effective_base} (SSL 校验: {'开' if SSL_VERIFY else '关'})")

    conn_limit = min(args.workers + 4, 24)
    connector = aiohttp.TCPConnector(limit=conn_limit, limit_per_host=conn_limit, ssl=SSL_VERIFY)
    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        tasks = [handle_one(session, obj, idx) for idx, obj in rows_todo_with_idx]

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

    if buffer:
        append_jsonl(out_abs, buffer)
    print(f"✅ 全部完成，结果已写出: {out_abs}")

    # 统计
    ok = [r for r in processed if "_dialogues_error" not in r and r.get("n_dialogues", 0) >= 0]
    failed = [r for r in processed if "_dialogues_error" in r]
    if ok:
        total_dlg = sum(r.get("n_dialogues", 0) for r in ok)
        print(f"成功样本: {len(ok)}/{len(processed)} | 失败样本: {len(failed)} | 总对话数: {total_dlg} | 平均/样本: {total_dlg/max(1,len(ok)):.2f}")
    else:
        print(f"⚠️ 没有成功样本，失败样本: {len(failed)}/{len(processed)}，请检查日志。")


def main():
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
