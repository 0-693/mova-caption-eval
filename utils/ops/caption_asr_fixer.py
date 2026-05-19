#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CaptionAsrFixer: 用 ASR 结果修正 Caption 中的说话内容

来源: fix_caption_with_asr.py
逻辑:
  1. 从 dialog 第一句开始依次与 ASR 匹配（最长公共子串锚点）
  2. 第一个匹配到的句做开头替换，之前不匹配的句在 caption 中删除
  3. 最后一句做结尾替换
  4. 不需要调用 API，纯本地文本处理

输入: item 需含 caption, dialog(list), asr
输出: item 更新 caption（修正后）, caption_original（修正前）
"""

import asyncio
import logging
from typing import Dict, Any, List

from ._io import load_jsonl, save_jsonl, pick_caption

logger = logging.getLogger("ops.caption_asr_fixer")


class CaptionAsrFixer:
    """用 ASR 修正 caption 中 dialog 引用的首句开头和末句结尾（纯本地，不调 API）"""

    def __init__(self, min_match_len: int = 2):
        self.min_match_len = min_match_len

    def process_one(self, item: dict) -> dict:
        """
        单条处理。返回修正后的 item（原地更新 caption，保留 caption_original）。
        若无修改则 item 不变。
        """
        from ..fix_caption_with_asr import process_item as asr_process_item
        caption = (item.get("caption") or item.get("solution") or "").strip()
        dialog = item.get("dialog", [])
        asr = (item.get("asr") or "").strip()
        if not caption or not dialog or not asr:
            return item

        item_copy = dict(item)
        item_copy["caption"] = caption
        new_item, detail = asr_process_item(item_copy, self.min_match_len)
        if detail.get("stats", {}).get("caption_modified"):
            new_item["caption_original"] = caption
            return new_item
        return item

    async def run(self, input_path: str, output_path: str, **kwargs) -> int:
        """批量处理 JSONL（纯本地，无需异步但保持接口一致）"""
        items = load_jsonl(input_path)
        if not items:
            return 0
        results = []
        modified = 0
        for item in items:
            result = self.process_one(item)
            results.append(result)
            if result.get("caption_original"):
                modified += 1
        save_jsonl(output_path, results)
        logger.info(f"CaptionAsrFixer: {len(items)} 条处理完成，{modified} 条被修正")
        return len(items)
