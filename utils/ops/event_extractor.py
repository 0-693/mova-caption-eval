#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EventExtractor: caption → events, n_events（复用 event-oss.py 逻辑）"""

import asyncio
import logging
from typing import Dict, List, Any

import aiohttp

from ._io import load_jsonl, append_jsonl, pick_caption, key_from_item
from ._api import call_oss_chat, safe_json_loads

logger = logging.getLogger("ops.event_extractor")

PROMPT_SYSTEM = """**Role:** You are an expert assistant specializing in fine-grained audio-visual content analysis. Your goal is to deconstruct dense video captions into structured, comprehensive, and non-redundant atomic key points.

**Objective:** Transform the provided video description into a list of independent key points that maximize the reconstruction of the original narrative while maintaining absolute precision.

**Core Requirements:**
- **Atomicity:** Each key point must represent a single, discrete event, action, or detail. Avoid compound sentences.
- **Exclusivity:** Ensure there is no information overlap or redundancy between key points.
- **Comprehensiveness:** The final list must capture all critical visual and auditory details from the source text to allow for full reconstruction.
- **Fidelity:** Maintain the highest level of descriptive accuracy without adding hallucinated details.

**Constraint & Language Rules:**
1. **Language Consistency:** The output language must match the language of the input description.
2. **Verbatim Content:** Dialogue, subtitles, or voiceovers provided in the source text must be preserved **exactly as written** in the original language. Do not translate or paraphrase spoken content.

**Output Format:** Present the results as a clean, numbered list of independent points."""

USER_PROMPT_TEMPLATE = """Extract all key information from the following video description and output an "events" list. You must cover: Scene/Environment, Character Appearance, Actions/Events, Dialogue/Audio, Objects/Props.

**Video Description:**
{caption}

Output **only** a JSON object: {{"events": ["Event 1", "Event 2", ...]}}"""


class EventExtractor:
    """caption → events, n_events"""

    def process_one(self, item: dict) -> dict:
        return asyncio.run(self._process_one_async(item))

    async def _process_one_async(self, item: dict) -> dict:
        caption = pick_caption(item)
        if not caption:
            item["events"] = []
            item["n_events"] = 0
            return item
        async with aiohttp.ClientSession() as session:
            events = await self._extract(caption, session)
        item["events"] = events
        item["n_events"] = len(events)
        return item

    async def _extract(self, caption: str, session: aiohttp.ClientSession) -> List[str]:
        messages = [
            {"role": "system", "content": PROMPT_SYSTEM},
            {"role": "user", "content": USER_PROMPT_TEMPLATE.format(caption=caption)},
        ]
        raw = await call_oss_chat(session, messages)
        data = safe_json_loads(raw)
        if data and isinstance(data.get("events"), list):
            return [str(e) for e in data["events"] if isinstance(e, str)]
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
                        item["events"] = []
                        item["n_events"] = 0
                    else:
                        events = await self._extract(caption, session)
                        item["events"] = events
                        item["n_events"] = len(events)
                    append_jsonl(output_path, item)
                    ok += 1

            todo = [item for item in items if key_from_item(item) not in done_keys]
            logger.info(f"EventExtractor: {len(todo)}/{len(items)} 条待处理")
            await asyncio.gather(*[_do(it) for it in todo], return_exceptions=True)
        return ok
