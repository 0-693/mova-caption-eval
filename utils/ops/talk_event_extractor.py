#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TalkEventExtractor: events → talk_events, talk_events_count（复用 extract-talk-events.py 逻辑）"""

import asyncio
import json
import logging
from typing import Dict, List, Any

import aiohttp

from ._io import load_jsonl, append_jsonl, key_from_item
from ._api import call_oss_chat, safe_json_loads

logger = logging.getLogger("ops.talk_event_extractor")

SYSTEM_PROMPT = """你是一个专业的视频内容分析师。你的任务是从给定的事件列表中筛选出所有包含"说话"行为的事件。

**判断标准**（满足任一即视为含说话行为的事件）：
1. 有明确的对话引用（引号内的说话内容）
2. 有说话动词（"说道"、"问道"、"回答"、"喊道"、"叫道"、"whisper"、"say"、"ask" 等）
3. 有明确的语音/旁白描述（"旁白说"、"画外音"、"voiceover"）
4. 有拟声词或感叹词（"啊！"、"哎"、"嗯"等，当有明确说话人时）

**不算说话的**：
- 仅描述字幕出现（"屏幕下方出现字幕"）
- 仅描述表情/动作（"她微笑"、"他点头"）
- 仅提及声音但不是说话（"背景音乐响起"、"雷声"）"""

USER_PROMPT_TEMPLATE = """请从以下事件列表中筛选出所有包含"说话"行为的事件，并以 JSON 格式返回。

事件列表：
{events}

输出格式：
{{"talk_events": ["含说话的事件1", "含说话的事件2", ...], "count": 数量}}"""


class TalkEventExtractor:
    """events → talk_events, talk_events_count（需先有 events 字段）"""

    def process_one(self, item: dict) -> dict:
        return asyncio.run(self._process_one_async(item))

    async def _process_one_async(self, item: dict) -> dict:
        events = item.get("events", [])
        if not events or not isinstance(events, list):
            item["talk_events"] = []
            item["talk_events_count"] = 0
            return item
        async with aiohttp.ClientSession() as session:
            talk_events = await self._extract(events, session)
        item["talk_events"] = talk_events
        item["talk_events_count"] = len(talk_events)
        return item

    async def _extract(self, events: List[str], session: aiohttp.ClientSession) -> List[str]:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT_TEMPLATE.format(
                events=json.dumps(events, ensure_ascii=False))},
        ]
        raw = await call_oss_chat(session, messages)
        data = safe_json_loads(raw)
        if data and isinstance(data.get("talk_events"), list):
            return [str(e) for e in data["talk_events"] if isinstance(e, str)]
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
                    events = item.get("events", [])
                    if not events or not isinstance(events, list):
                        item["talk_events"] = []
                        item["talk_events_count"] = 0
                    else:
                        talk_events = await self._extract(events, session)
                        item["talk_events"] = talk_events
                        item["talk_events_count"] = len(talk_events)
                    append_jsonl(output_path, item)
                    ok += 1

            todo = [it for it in items if key_from_item(it) not in done_keys]
            logger.info(f"TalkEventExtractor: {len(todo)}/{len(items)} 条待处理")
            await asyncio.gather(*[_do(it) for it in todo], return_exceptions=True)
        return ok
