#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MTDExtractor: video_path → asr, mtd_transcription（复用 mtd_wrapper.py）"""

import asyncio
import logging
from typing import Dict, Any

from ._io import load_jsonl, append_jsonl, pick_video_path

logger = logging.getLogger("ops.mtd_extractor")


class MTDExtractor:
    """video_path → asr, mtd_transcription"""

    def process_one(self, item: dict) -> dict:
        from ..mtd_wrapper import process_item_with_retry
        vp = pick_video_path(item)
        if not vp:
            logger.warning("MTDExtractor: 无 video_path，跳过")
            return item
        result = asyncio.run(process_item_with_retry(item))
        return result

    async def run(self, input_path: str, output_path: str, workers: int = 4) -> int:
        from ..mtd_wrapper import process_item_with_retry
        items = load_jsonl(input_path)
        if not items:
            return 0
        done_keys = set()
        for r in load_jsonl(output_path):
            vp = pick_video_path(r)
            if vp:
                done_keys.add(vp)
        sem = asyncio.Semaphore(workers)
        ok = 0

        async def _do(item):
            nonlocal ok
            async with sem:
                try:
                    result = await process_item_with_retry(item)
                    append_jsonl(output_path, result)
                    ok += 1
                except Exception as e:
                    logger.warning(f"MTDExtractor 失败: {e}")

        todo = [it for it in items if pick_video_path(it) not in done_keys]
        logger.info(f"MTDExtractor: {len(todo)}/{len(items)} 条待处理")
        await asyncio.gather(*[_do(it) for it in todo], return_exceptions=True)
        return ok
