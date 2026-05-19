#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
共享 API 客户端 - 统一管理 API 配置、调用、JSON 解析、文本清洗
所有 metric 共用此模块，避免重复代码

支持多端点负载均衡：当 INF_API_BASE 未设置时，从多个端点随机选择，
单端点 401/失败时重试可切换到其他端点（与 event-oss、extract-dialogues-oss 对齐）
"""

import os
import re
import ast
import json
import random
import asyncio
import logging
from typing import List, Dict, Optional, Any, Union

import aiohttp

logger = logging.getLogger("api_client")

# ======================== 全局 API 配置 ========================
# 通过环境变量覆盖，所有 metric 共用同一套配置

_DEFAULT_KEY = "m9/aCBFAy4sHzMD27018GKgHqCunpP+UtZawVRGg1O4="
API_KEY = (os.getenv("INF_API_KEY") or _DEFAULT_KEY).strip() or _DEFAULT_KEY
API_BASE = (os.getenv("INF_API_BASE") or "").strip()  # 空则启用多端点
API_MODEL = os.getenv("INF_MODEL", "gpt-oss-120")
API_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "300"))
API_TEMPERATURE = float(os.getenv("EVAL_TEMPERATURE", "0"))
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "20"))

BASE_URLS_WITH_WEIGHTS = [
    ("https://mhmg5dh9m5kpcdpbmdgqjp9cc8p9cdp5.openapi-qb.sii.edu.cn/v1", 1),
]
BASE_URLS = [url for url, _ in BASE_URLS_WITH_WEIGHTS]


def _get_chat_url() -> str:
    """获取当前请求的 chat URL：INF_API_BASE 已设置则用单端点，否则多端点随机"""
    if API_BASE:
        base = API_BASE.rstrip("/")
    else:
        weights = [w for _, w in BASE_URLS_WITH_WEIGHTS]
        base = random.choices(BASE_URLS, weights=weights, k=1)[0]
    return f"{base}/chat/completions"


# ======================== 文本清洗 ========================

def strip_think(text: Optional[str]) -> str:
    """移除 <think>...</think> 内容，返回干净文本"""
    if not text or not isinstance(text, str):
        return ""
    s = re.sub(r"<think[^>]*>[\s\S]*?</think>", "", text, flags=re.IGNORECASE)
    s = re.split(r"<think[^>]*>", s, flags=re.IGNORECASE)[0]
    return s.strip()


# ======================== JSON 解析 ========================

def _extract_top_level_jsons(text: str) -> List[str]:
    """提取文本中所有顶层 JSON 对象或数组（栈匹配括号）"""
    results = []
    i = 0
    while i < len(text):
        if text[i] in ('{', '['):
            stack = []
            start = i
            j = i
            in_string = False
            escape = False
            while j < len(text):
                char = text[j]
                if char == '"' and not escape:
                    in_string = not in_string
                elif char == '\\' and not escape:
                    escape = True
                    j += 1
                    continue
                if not in_string:
                    if char in ('{', '['):
                        stack.append(char)
                    elif char in ('}', ']'):
                        if stack:
                            stack.pop()
                            if not stack:
                                results.append(text[start:j + 1])
                                i = j + 1
                                break
                escape = False
                j += 1
            if stack:
                i += 1
        else:
            i += 1
    return results


def safe_json_loads(s: str) -> Optional[Union[Dict, List]]:
    """
    从 LLM 返回文本中提取 JSON 对象或数组。
    处理: markdown 代码块、<|channel|> 标签、多余文本包裹。
    同时支持 {...} 和 [...] 顶层结构。
    """
    if not isinstance(s, str):
        return None
    txt = s.strip()
    if not txt:
        return None
    txt = re.sub(r"<\|[^|>]+\|>", "", txt)

    json_match = re.search(r"```(?:json)?\s*\n(.*?)\n```", txt, re.DOTALL)
    if json_match:
        txt = json_match.group(1).strip()

    candidates = _extract_top_level_jsons(txt)

    if not candidates:
        first_brace = txt.find("{")
        last_brace = txt.rfind("}")
        first_bracket = txt.find("[")
        last_bracket = txt.rfind("]")
        if 0 <= first_brace < last_brace:
            candidates.append(txt[first_brace:last_brace + 1])
        if 0 <= first_bracket < last_bracket:
            candidates.append(txt[first_bracket:last_bracket + 1])

    for json_str in reversed(candidates):
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            try:
                return ast.literal_eval(json_str)
            except (ValueError, SyntaxError):
                continue
    return None


# ======================== API 调用 ========================

async def call_api(
    messages: List[Dict[str, str]],
    session: aiohttp.ClientSession,
    retries: int = 5,
    max_tokens: int = 8192,
) -> str:
    """
    异步调用 LLM Chat API，带自动重试。
    INF_API_BASE 未设置时，每次重试会从多端点中随机选择，提高成功率。
    """
    if not API_KEY:
        raise RuntimeError("未设置 INF_API_KEY 环境变量，评测 API 无法调用")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}",
    }
    payload = {
        "model": API_MODEL,
        "messages": messages,
        "temperature": API_TEMPERATURE,
        "max_tokens": max_tokens,
    }
    timeout = aiohttp.ClientTimeout(total=API_TIMEOUT)
    last_err: Optional[Exception] = None

    for attempt in range(retries):
        chat_url = _get_chat_url()
        try:
            async with session.post(chat_url, headers=headers, json=payload, timeout=timeout) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    err_msg = f"HTTP {resp.status}"
                    if resp.status in (401, 403):
                        err_msg += f" (认证失败，请检查 INF_API_KEY 是否有效): {body[:300]}"
                    elif body:
                        err_msg += f": {body[:200]}"
                    raise RuntimeError(err_msg)
                data = await resp.json()
                content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
                if not isinstance(content, str):
                    raise ValueError("响应中无有效 content")
                return content
        except Exception as e:
            last_err = e
            if attempt < retries - 1:
                wait = min(2.0 * (attempt + 1), 15.0)
                err_low = str(e).lower()
                if any(k in err_low for k in ("401", "403", "rate", "timeout", "503")):
                    wait = min(wait, 5.0)
                logger.debug(f"API 调用失败 (attempt {attempt+1}/{retries}): {e}, 等待 {wait}s")
                await asyncio.sleep(wait)
            else:
                raise RuntimeError(f"API 调用失败 ({retries}次重试后): {e}") from e

    raise RuntimeError(f"API 调用失败: {last_err}")


async def call_api_json(
    messages: List[Dict[str, str]],
    session: aiohttp.ClientSession,
    retries: int = 5,
    max_tokens: int = 8192,
) -> Optional[Union[Dict, List]]:
    """调用 API 并解析返回的 JSON（支持 dict 和 list）"""
    content = await call_api(messages, session, retries, max_tokens)
    return safe_json_loads(content)
