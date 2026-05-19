#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""冗余度指标: redundancy_score (0-10), repetition_reward = (score - 10) / 10"""

from typing import List, Dict, Any, Union

import aiohttp

from .base import EvalMetric
from ..registry import register_metric
from ..api_client import call_api_json, strip_think

# ======================== Prompts ========================

SYSTEM_PROMPT = """你是一个专业的文本质量分析师。你的任务是分析视频描述文本中的真正的信息冗余问题。

什么是真正的重复（需要惩罚）：
1. 同一场景/事件被多次描述
2. 段落间信息无增益
3. 缺乏时序推进

以下情况【不算重复】：
1. 对话+字幕同时出现
2. 开头总结+正文展开
3. 时序推进中场景元素的合理重现
4. 引用原文台词

评分标准（0-10分）：
- 10分：无冗余重复，结构清晰，信息密度高
- 7-9分：偶有轻微重复，整体结构良好
- 4-6分：有明显的信息冗余
- 1-3分：严重冗余
- 0分：极度冗余

请返回 JSON 格式：
{"score": <0-10>, "repeated_content": ["..."], "has_temporal_structure": true/false}"""

USER_PROMPT = """请分析以下视频描述文本的信息冗余情况，并严格按 system 指令打分。

视频描述：
{caption}

只输出一个 JSON 对象：
{{"score": <0-10>, "repeated_content": ["..."], "has_temporal_structure": true/false}}"""


# ======================== Metric ========================

@register_metric("redundancy")
class RedundancyMetric(EvalMetric):
    """冗余度: score (0-10), repetition_reward = (score - 10) / 10"""

    async def eval_single(self, completion, solution, session, video_path=None, **kw) -> Dict[str, Any]:
        caption = strip_think(completion)
        if not caption:
            return {"reward": 1.0, "score": 10.0, "repeated_count": 0, "has_temporal_structure": True,
                    "video": video_path, "ground_truth": strip_think(solution), "pred_text": caption}

        msg = [{"role": "system", "content": SYSTEM_PROMPT},
               {"role": "user", "content": USER_PROMPT.format(caption=caption)}]

        data = await call_api_json(msg, session, max_tokens=2048)
        if data and "score" in data:
            score = max(0.0, min(10.0, float(data["score"])))
            repeated = data.get("repeated_content", [])
            repeated_count = len(repeated) if isinstance(repeated, list) else 0
            has_ts = bool(data.get("has_temporal_structure", False))
            return {
                "reward": score / 10.0,
                "score": score,
                "repeated_count": repeated_count,
                "has_temporal_structure": has_ts,
                "video": video_path,
                "ground_truth": strip_think(solution),
                "pred_text": caption,
                "repeated_content": repeated if isinstance(repeated, list) else [],
            }
        return {"reward": 0.0, "score": 0.0, "repeated_count": 0, "has_temporal_structure": False,
                "video": video_path, "ground_truth": strip_think(solution), "pred_text": caption}
