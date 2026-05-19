#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DialogExtractor: caption → dialogues, n_dialogues（复用 extract-dialogues-oss.py 逻辑）"""

import asyncio
import logging
from typing import Dict, List, Any

import aiohttp

from ._io import load_jsonl, append_jsonl, pick_caption, key_from_item
from ._api import call_oss_chat, safe_json_loads

logger = logging.getLogger("ops.dialog_extractor")

PROMPT_SYSTEM = """你是一个专业的对话提取专家。请从给定的文本中提取所有**实际说出的对话**。

**提取分析步骤：**
1. **第一步 - 整理说话逻辑**：通读全文，识别所有出现的人物角色，按时间顺序梳理谁在什么时候说了什么。
2. **第二步 - 匹配说话人与对话**：找到明确的说话动词（"说道"、"回答"、"问道"、"喊道"等），确认说话动词前的主语。
3. **第三步 - 提取对话**：只提取有明确说话人的对话，保持原文，不改写，按时间顺序排列。

**重要提示：**
- 只提取有明确引号或说话动词的内容
- **特别注意**：不要把"屏幕下方显示字幕"等字幕描述当作对话
- 同一个人的不同称呼要统一，忠于文本原始描述"""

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
{text}"""


class DialogExtractor:
    """caption → dialogues, n_dialogues"""

    def process_one(self, item: dict) -> dict:
        return asyncio.run(self._process_one_async(item))

    async def _process_one_async(self, item: dict) -> dict:
        caption = pick_caption(item)
        if not caption:
            item["dialogues"] = []
            item["n_dialogues"] = 0
            return item
        async with aiohttp.ClientSession() as session:
            dialogues = await self._extract(caption, session)
        item["dialogues"] = dialogues
        item["n_dialogues"] = len(dialogues)
        return item

    async def _extract(self, text: str, session: aiohttp.ClientSession) -> List[Dict]:
        messages = [
            {"role": "system", "content": PROMPT_SYSTEM},
            {"role": "user", "content": USER_PROMPT_TEMPLATE.format(text=text)},
        ]
        raw = await call_oss_chat(session, messages)
        data = safe_json_loads(raw)
        if data and isinstance(data.get("dialogues"), list):
            return [d for d in data["dialogues"] if isinstance(d, dict) and "speaker" in d and "content" in d]
        return []

    async def run(self, input_path: str, output_path: str, workers: int = 8) -> int:
        items = load_jsonl(input_path)
        if not items:
            return 0
        done_keys = {key_from_item(r) for r in load_jsonl(output_path)} if output_path else set()
        sem = asyncio.Semaphore(workers)
        ok = 0

        async with aiohttp.ClientSession() as session:
            async def _do(item):
                nonlocal ok
                async with sem:
                    caption = pick_caption(item)
                    if not caption:
                        item["dialogues"] = []
                        item["n_dialogues"] = 0
                    else:
                        dialogues = await self._extract(caption, session)
                        item["dialogues"] = dialogues
                        item["n_dialogues"] = len(dialogues)
                    append_jsonl(output_path, item)
                    ok += 1

            todo = [item for item in items if key_from_item(item) not in done_keys]
            logger.info(f"DialogExtractor: {len(todo)}/{len(items)} 条待处理")
            await asyncio.gather(*[_do(it) for it in todo], return_exceptions=True)
        return ok
