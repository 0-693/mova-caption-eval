#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""事件召回率指标: reward = 1 - miss_rate, 同时返回 EER / hull_rate / neutral_rate"""

import json
import re
import unicodedata
from typing import List, Dict, Optional, Any, Union

import aiohttp

from .base import EvalMetric
from ..registry import register_metric
from ..api_client import call_api_json, strip_think

# ======================== Prompts ========================

EXTRACT_SYSTEM = """**Role:** You are an expert assistant specializing in fine-grained audio-visual content analysis. Your goal is to deconstruct dense video captions into structured, comprehensive, and non-redundant atomic key points.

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

EXTRACT_USER = """Extract all key information from the following video description and output an "events" list. You must cover: Scene/Environment, Character Appearance, Actions/Events, Dialogue/Audio, Objects/Props.

**Video Description:**
{caption}

Output **only** a JSON object: {{"events": ["Event 1", "Event 2", ...]}}"""

NLI_SYSTEM = """你是一名擅长视频理解的自然语言推理（NLI）专家。你的任务是判断给定的视频描述在语义上是否支持、矛盾，或与一组事件无关。请基于语义含义进行判断，而不是依赖字面词汇的完全匹配。"""

NLI_USER = """你将获得一段视频描述和一个事件列表。请针对每一个事件，判断视频描述与该事件之间的语义关系，分类为：entailment（蕴含）、neutral（中立）、contradiction（矛盾）。

视频描述：
{caption}

事件列表：
{events}

请**仅**输出如下格式的 JSON 对象，且 events 数组顺序必须与输入事件列表顺序一致：
{{"events": [{{"event": "事件文本", "relationship": "entailment | neutral | contradiction"}}]}}"""


def _norm(x):
    """与 multitalk _norm_event 一致：NFKC + 空白折叠"""
    if x is None:
        return ""
    t = unicodedata.normalize("NFKC", str(x)).strip()
    t = re.sub(r"\s+", " ", t)
    return t


# ======================== Metric ========================

@register_metric("event_recall")
class EventRecallMetric(EvalMetric):
    """事件召回率 + 幻觉率 + 中立率"""

    def required_fields(self) -> List[str]:
        return ["events"]

    async def eval_single(self, completion, solution, session, events=None, video_path=None, **kw) -> Dict[str, Any]:
        gt_caption = strip_think(solution)
        pred_caption = strip_think(completion)

        gt_events = events if isinstance(events, list) and events else await self._extract(gt_caption, session)
        pred_events = await self._extract(pred_caption, session)

        n_gt = len(gt_events)
        n_pred = len(pred_events)

        if n_gt == 0:
            return {
                "reward": 1.0,
                "gt_events": 0, "pred_events": n_pred,
                "missed": 0, "hallucinated": 0, "neutral": 0,
                "video": video_path, "ground_truth": gt_caption, "pred_text": pred_caption,
                "gt_events_list": gt_events, "pred_events_list": pred_events,
                "recall_judgements": [], "precision_judgements": [],
            }

        recall_data = await self._nli(pred_caption, gt_events, session)
        # 优先按索引匹配（NLI 返回顺序与输入一致），避免 event 文本差异导致误判
        missed_events = []
        for i, e in enumerate(gt_events):
            if recall_data and i < len(recall_data):
                rel = str(recall_data[i].get("relationship", "")).strip().lower()
            else:
                rel = ""
            if rel != "entailment":
                missed_events.append(e)
        missed = len(missed_events)

        hallucinated_events = []
        neutral_events = []
        precision_data = None
        if n_pred > 0:
            precision_data = await self._nli(gt_caption, pred_events, session)
            if precision_data:
                for i, e in enumerate(pred_events):
                    if i < len(precision_data):
                        rel = str(precision_data[i].get("relationship", "")).strip().lower()
                    else:
                        rel = "neutral"
                    if rel == "contradiction":
                        hallucinated_events.append(e)
                    elif rel == "neutral":
                        neutral_events.append(e)
        hallucinated = len(hallucinated_events)
        neutral = len(neutral_events)

        reward = 1.0 - missed / n_gt
        return {
            "reward": reward,
            "gt_events": n_gt,
            "pred_events": n_pred,
            "missed": missed,
            "hallucinated": hallucinated,
            "neutral": neutral,
            "video": video_path,
            "ground_truth": gt_caption,
            "pred_text": pred_caption,
            "gt_events_list": gt_events,
            "pred_events_list": pred_events,
            "recall_judgements": recall_data or [],
            "precision_judgements": precision_data or [],
            "missed_events": missed_events,
            "hallucinated_events": hallucinated_events,
            "neutral_events": neutral_events,
        }

    async def _extract(self, caption: str, session) -> List[str]:
        if not caption:
            return []
        msg = [{"role": "system", "content": EXTRACT_SYSTEM},
               {"role": "user", "content": EXTRACT_USER.format(caption=caption)}]
        data = await call_api_json(msg, session)
        if data and isinstance(data.get("events"), list):
            return [str(e) for e in data["events"] if isinstance(e, str) and "<" not in e]
        return []

    async def _nli(self, caption: str, events: List[str], session) -> Optional[List[Dict]]:
        if not caption or not events:
            return []
        msg = [{"role": "system", "content": NLI_SYSTEM},
               {"role": "user", "content": NLI_USER.format(
                   caption=caption,
                   events=json.dumps(events, ensure_ascii=False))}]
        data = await call_api_json(msg, session)
        if data and isinstance(data.get("events"), list):
            return data["events"]
        return None
