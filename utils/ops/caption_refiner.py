#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CaptionRefiner: ASR 替换 + GPT 润色

来源: refine_caption_with_gpt.py
流程:
  1. 先调用 CaptionAsrFixer 逻辑做 ASR 替换（首句/末句修正，不匹配句删除）
  2. 若 caption 因 ASR 被修改（或 always_gpt=True），调用 GPT 润色
  3. GPT 只做最小限度润色：语句通顺、删除空引号的上下文衔接

输入: item 需含 caption, dialog(list), asr
输出: item 更新 caption（润色后）, caption_original
"""

import re
import json
import asyncio
import logging
from typing import Dict, List, Any, Optional, Tuple

import aiohttp

from ._io import load_jsonl, save_jsonl, pick_caption
from ._api import call_oss_chat

logger = logging.getLogger("ops.caption_refiner")

THINK_PATTERN = re.compile(r"<think[^>]*>[\s\S]*?</think>", flags=re.IGNORECASE)
CHANNEL_FINAL_PATTERN = re.compile(
    r"<\|channel\|>\s*final\s*<\|message\|>(.*)", re.DOTALL | re.IGNORECASE,
)
TAG_PATTERN = re.compile(r"<\|[^|]+\|>")
ASR_BRACKET_PATTERN = re.compile(r"\[[^\]]*\]")

REFINE_SYSTEM_PROMPT = """你是一个视频描述润色助手。你会收到一段视频的 caption（可能已经根据 ASR 对其中引用的说话内容做了替换或删减）、对话列表 dialog、以及 ASR 转写 asr。

你的任务：在**不改变事实、不增删信息**的前提下，对 caption 做**最小限度**的润色，使得：
1. 语句通顺、逻辑连贯；
2. 若 caption 中某些原本引用对话的地方被改成了空引号 "" 或前后文不连贯（例如因为该句对话已被删除），请仅对前后句做最少修改，使该段描述仍然读起来自然、有逻辑；
3. 不要重写整段，不要添加新的描述或解释，只做必要的衔接与语序调整。

**输出格式**：你必须且仅输出润色后的完整 caption 正文，不要输出任何分析、思考过程、标签（如 <|channel|>、<|message|> 等）、解释或标题。直接以 caption 的第一句话开头，以最后一句话结束。"""


def _strip_asr_brackets(text: str) -> str:
    if not isinstance(text, str) or not text:
        return text
    cleaned = re.sub(ASR_BRACKET_PATTERN, "", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def _postprocess(raw: str) -> str:
    if not isinstance(raw, str):
        return ""
    txt = raw.strip()
    m = CHANNEL_FINAL_PATTERN.search(txt)
    if m:
        txt = m.group(1)
    else:
        txt = re.sub(TAG_PATTERN, "", txt)
    txt = re.sub(TAG_PATTERN, "", txt)
    txt = re.sub(THINK_PATTERN, "", txt).strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```\w*\n?", "", txt)
        txt = re.sub(r"\n?```\s*$", "", txt)
        txt = txt.strip()
    return txt


def _build_user_prompt(caption: str, dialog: list, asr: str) -> str:
    dialog_str = json.dumps(dialog, ensure_ascii=False, indent=2)
    return f"""请对以下 caption 做最小限度润色，保证通顺有逻辑。若存在被删除的对话（引号内为空），请微调上下文使段落连贯。只输出润色后的 caption，不要其它内容。

**【Caption】（待润色）**
{caption}

**【Dialog】（对话列表，供参考）**
{dialog_str}

**【ASR】（转写原文，供参考）**
{asr}

**【要求】** 仅输出润色后的 caption 全文。禁止输出分析、思考、或任何 <|...|> 类标签，直接以 caption 正文开头并结尾。"""


class CaptionRefiner:
    """ASR 替换 + GPT 润色"""

    def __init__(self, min_match_len: int = 2, skip_asr: bool = False, always_gpt: bool = True):
        self.min_match_len = min_match_len
        self.skip_asr = skip_asr
        self.always_gpt = always_gpt

    def _do_asr_replace(self, item: dict) -> Tuple[dict, bool, str]:
        """做 ASR 替换阶段，返回 (item_after, was_modified, caption_orig)"""
        from ..fix_caption_with_asr import process_item as asr_process_item
        caption_orig = (item.get("caption") or item.get("solution") or "").strip()
        if not caption_orig:
            return dict(item), False, caption_orig
        if self.skip_asr:
            return dict(item), False, caption_orig

        item_copy = dict(item)
        item_copy["caption"] = caption_orig
        new_item, detail = asr_process_item(item_copy, self.min_match_len)
        modified = detail.get("stats", {}).get("caption_modified", False)
        if modified:
            return new_item, True, caption_orig
        return dict(item), False, caption_orig

    async def _gpt_refine(
        self, caption: str, dialog: list, asr: str, session: aiohttp.ClientSession
    ) -> str:
        messages = [
            {"role": "system", "content": REFINE_SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_prompt(caption, dialog, asr)},
        ]
        raw = await call_oss_chat(session, messages)
        return _postprocess(raw)

    def process_one(self, item: dict) -> dict:
        """同步处理单条：ASR 替换 + GPT 润色"""
        item_after, was_modified, caption_orig = self._do_asr_replace(item)
        caption_after = (item_after.get("caption") or caption_orig).strip()
        dialog = item_after.get("dialog", [])
        asr = _strip_asr_brackets((item_after.get("asr") or "").strip())

        need_gpt = self.always_gpt or was_modified
        if not need_gpt or not caption_after:
            if was_modified:
                item_after["caption_original"] = caption_orig
            return item_after

        refined = asyncio.run(self._refine_one(caption_after, dialog, asr))
        if refined:
            item_after["caption"] = refined
        if "caption_original" not in item_after:
            item_after["caption_original"] = caption_orig
        return item_after

    async def _refine_one(self, caption: str, dialog: list, asr: str) -> str:
        async with aiohttp.ClientSession() as session:
            return await self._gpt_refine(caption, dialog, asr, session)

    async def run(self, input_path: str, output_path: str, workers: int = 8, **kwargs) -> int:
        """批量处理：先同步做 ASR 替换，再对需要 GPT 的条异步并发"""
        items = load_jsonl(input_path)
        if not items:
            return 0

        prepared = []
        for item in items:
            item_after, was_modified, caption_orig = self._do_asr_replace(item)
            caption_after = (item_after.get("caption") or caption_orig).strip()
            dialog = item_after.get("dialog", [])
            asr = _strip_asr_brackets((item_after.get("asr") or "").strip())
            need_gpt = (self.always_gpt or was_modified) and caption_after
            prepared.append((item_after, need_gpt, caption_after, dialog, asr, caption_orig))

        need_gpt_count = sum(1 for _, ng, *_ in prepared if ng)
        logger.info(f"CaptionRefiner: {len(items)} 条，ASR 后需 GPT {need_gpt_count} 条")

        sem = asyncio.Semaphore(workers)
        results = [None] * len(items)

        async with aiohttp.ClientSession() as session:
            async def _do(idx: int):
                item_after, need_gpt, caption_after, dialog, asr, caption_orig = prepared[idx]
                if need_gpt:
                    async with sem:
                        try:
                            refined = await self._gpt_refine(caption_after, dialog, asr, session)
                            if refined:
                                item_after["caption"] = refined
                        except Exception as e:
                            logger.warning(f"CaptionRefiner GPT 失败 ({idx}): {e}")
                if "caption_original" not in item_after and caption_orig:
                    item_after["caption_original"] = caption_orig
                results[idx] = item_after

            await asyncio.gather(*[_do(i) for i in range(len(items))], return_exceptions=True)

        save_jsonl(output_path, [r for r in results if r])
        logger.info(f"CaptionRefiner: {len(items)} 条处理完成 → {output_path}")
        return len(items)
