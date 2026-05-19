#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MergeOperator: 按 video_path 合并多个 JSONL 文件的字段"""

import logging
from typing import List, Dict, Any

from ._io import load_jsonl, save_jsonl, key_from_item

logger = logging.getLogger("ops.merge")


class MergeOperator:
    """按 video_path 合并两个或多个 JSONL，后者字段覆盖前者"""

    def process_one(self, item: dict) -> dict:
        return item

    async def run(self, input_paths: List[str], output_path: str) -> int:
        merged: Dict[str, dict] = {}
        order: List[str] = []
        for p in input_paths:
            for item in load_jsonl(p):
                key = key_from_item(item)
                if not key:
                    continue
                if key not in merged:
                    order.append(key)
                    merged[key] = {}
                merged[key].update(item)
        result = [merged[k] for k in order if k in merged]
        save_jsonl(output_path, result)
        logger.info(f"MergeOperator: 合并 {len(result)} 条 → {output_path}")
        return len(result)
