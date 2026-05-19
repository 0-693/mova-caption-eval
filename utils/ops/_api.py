#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
共享 OSS Chat API 调用（多端点负载均衡，与 event-oss / extract-dialogues-oss 对齐）
"""

import os
import re
import ast
import json
import random
import asyncio
import logging
from typing import List, Dict, Optional, Any

import aiohttp

logger = logging.getLogger("ops._api")

_DEFAULT_KEY = "m9/aCBFAy4sHzMD27018GKgHqCunpP+UtZawVRGg1O4="
API_KEY = (os.getenv("INF_API_KEY") or _DEFAULT_KEY).strip() or _DEFAULT_KEY
API_BASE = (os.getenv("INF_API_BASE") or "").strip()
API_MODEL = os.getenv("INF_MODEL", "default")
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "300"))
EVAL_TEMPERATURE = float(os.getenv("EVAL_TEMPERATURE", "0"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "5"))

BASE_URLS_WITH_WEIGHTS = [
    ("https://dckhjkhmh59ecakqkjjpjdge9mbadbbe.openapi-qb-ai.sii.edu.cn/v1", 2),
    ("https://mhmg5dh9m5kpcdpbmdgqjp9cc8p9cdp5.openapi-qb.sii.edu.cn/v1", 1),
    ("https://98qqgohodcpgcqbgmqbhbqmokacdjhce.openapi-qb.sii.edu.cn/v1", 2),
]
BASE_URLS = [url for url, _ in BASE_URLS_WITH_WEIGHTS]


def _select_base_url() -> str:
    if API_BASE:
        return API_BASE.rstrip("/")
    weights = [w for _, w in BASE_URLS_WITH_WEIGHTS]
    return random.choices(BASE_URLS, weights=weights, k=1)[0]


async def call_oss_chat(
    session: aiohttp.ClientSession,
    messages: List[Dict[str, str]],
    max_retries: int = MAX_RETRIES,
    max_tokens: int = 8192,
) -> str:
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}",
    }
    payload = {
        "model": API_MODEL,
        "messages": messages,
        "temperature": EVAL_TEMPERATURE,
        "max_tokens": max_tokens,
    }
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        base_url = _select_base_url()
        chat_url = f"{base_url.rstrip('/')}/chat/completions"
        try:
            timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)
            async with session.post(chat_url, headers=headers, json=payload, timeout=timeout) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    raise RuntimeError(f"HTTP {resp.status}: {text[:300]}")
                data = await resp.json()
                content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
                if not isinstance(content, str):
                    raise ValueError("无有效 content")
                return content.strip()
        except Exception as e:
            last_err = e
            if attempt < max_retries - 1:
                wait = min(3.0 * (attempt + 1), 15.0)
                logger.debug(f"API 失败 ({attempt+1}/{max_retries}): {e}, 等待 {wait}s")
                await asyncio.sleep(wait)
            else:
                raise RuntimeError(f"OSS Chat 调用失败（{max_retries}次重试后）: {e}") from e
    raise RuntimeError(f"OSS Chat 调用失败: {last_err}")


def safe_json_loads(s: str) -> Optional[Dict]:
    if not isinstance(s, str):
        return None
    txt = s.strip()
    txt = re.sub(r"<\|[^|>]+\|>", "", txt)
    txt = re.sub(r"<think[^>]*>[\s\S]*?</think>", "", txt, flags=re.IGNORECASE)
    m = re.search(r"```(?:json)?\s*\n(.*?)\n```", txt, re.DOTALL)
    if m:
        txt = m.group(1).strip()
    first, last = txt.find("{"), txt.rfind("}")
    if 0 <= first < last:
        block = txt[first:last + 1]
        try:
            return json.loads(block)
        except json.JSONDecodeError:
            try:
                return ast.literal_eval(block)
            except (ValueError, SyntaxError):
                pass
    return None
