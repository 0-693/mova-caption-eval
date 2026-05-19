#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cpPER/cpWER 对话准确率指标
对齐参考实现 eval-gpt-oss-talk-cpper-v2.py：
  - LLM 提取对话 + 匹配说话人（单次调用）
  - 合并所有同一说话人内容
  - 逐说话人语言检测 → 对应指标（Chinese→cpPER, English→cpWER, Other→cpCER）
  - 额外 pred speaker 计为插入错误
  - primary_score = total_errors / total_denominator * 100
"""

import json
from typing import List, Dict, Tuple, Any

import aiohttp

from .base import EvalMetric
from ..registry import register_metric
from ..api_client import call_api_json, strip_think
from ..cpper.calc import (
    merge_all_speaker_content,
    calculate_speaker_errors,
    calculate_cpcer_with_mapping,
    calculate_plain_cer,
)

# ======================== Prompts (对齐参考代码) ========================

SYSTEM_PROMPT = """你是一个专业的视频对话分析专家。

**任务：从预测文本中提取对话，并将说话人与 GT 对齐**

### 第一步：提取对话

说话人标注规则（关键）：
1. 对同一人使用一致的标签
   - 正确：同一个旁白始终用"旁白"标注
   - 错误：同一个旁白混用"旁白"、"男性旁白"、"narrator"
2. 优先使用具体描述而非泛指：
   - 正确："白发女子"、"穿红衣的男子"、"猪猪侠"
   - 错误："另一个角色"、"某人"、"someone"
3. 使用角色名称（如果提及）："韩立"、"猪猪侠"、"Hedge"、"佩妮"、"谢尔顿"

内容提取规则：
1. 提取引号内的准确说话内容
2. 保持原始语言（不要翻译）
3. 仅当完全没有任何说话/对话时返回 []

**重要提示：**
- 提取有明确引号或"说道"、"回答"、"问道"等说话动词的内容
- **特别注意**：不要把"屏幕下方显示字幕"、"此时屏幕下方显示字幕"等字幕描述当作对话

### 第二步：说话人匹配
根据真实视频描述文本与预测视频描述文本，将基准真实值（GT）中的说话人与模型预测值（Pred）中的说话人进行逻辑对齐。
分析每个说话人在各自视频描述中的角色和特征，建立对应关系。

**匹配优先级：**
1. **角色名称**：具体角色名必须匹配（如"韩立"、"佩妮"）
2. **位置信息**：左侧对左边，右侧对右边，中间对中央
3. **外观特征**：允许相近描述
4. **性别**：性别必须一致
5. **说话顺序**：辅助参考

**匹配原则：**
- 一对一映射
- 找不到对应设为 null
- 保持原样，不要改写

**输出格式（JSON）：**
{
  "dialogues": [
    {"speaker": "说话人描述", "content": "对话内容"},
    ...
  ],
  "mapping": [
    {"gt_speaker": "GT说话人", "pred_speaker": "Pred说话人"},
    ...
  ]
}
"""

USER_PROMPT = """**GT 视频描述：**
{gt_caption}

**GT 对话列表（参考标注方式）：**
{gt_speech}

**Pred 视频描述（需要提取对话并匹配说话人）：**
{pred_text}

**任务：**
1. 根据"GT 视频描述"与"GT 对话列表"，参考 GT 的标注方式，从 Pred 视频描述中提取对话
2. 根据"GT 视频描述"与"GT 对话列表"，将提取的 Pred 说话人与 GT 说话人进行匹配

直接输出 JSON 结果："""


# ======================== Helpers ========================

def _concat_content(dialogues: list) -> str:
    parts = []
    for d in dialogues:
        c = d.get("content", "") if isinstance(d, dict) else getattr(d, "content", "")
        if c:
            parts.append(c)
    return " ".join(parts)


# ======================== Metric ========================

@register_metric("cpper_wer")
class CpPerWerMetric(EvalMetric):
    """
    cpPER/cpWER 对话准确率。
    对齐 eval-gpt-oss-talk-cpper-v2.py 的逐说话人计算逻辑。
    """

    def required_fields(self) -> List[str]:
        return ["dialog", "speaker_annotation"]

    async def eval_single(self, completion, solution, session,
                          dialog=None, speaker_annotation=None, video_path=None, **kw) -> Dict[str, Any]:
        empty_result = {
            "reward": 0.0, "primary_score": 0.0, "primary_metric": "",
            "overall_metrics": None,
            "chinese_chars": 0, "chinese_errors": 0,
            "english_words": 0, "english_errors": 0,
            "other_chars": 0, "other_errors": 0,
            "total_errors": 0, "total_denominator": 0,
            "video": video_path, "ground_truth": strip_think(solution), "pred_text": strip_think(completion),
        }
        if not dialog or not isinstance(dialog, list):
            return empty_result
        if speaker_annotation is not None and not speaker_annotation:
            return empty_result

        gt_text = strip_think(solution)
        pred_text = strip_think(completion)

        pred_dialogues, speaker_mapping = await self._extract_and_match(
            dialog, gt_text, pred_text, session)

        if not pred_dialogues:
            return empty_result

        # 合并所有同一说话人内容（与参考代码 merge_consecutive_speakers 对齐）
        gt_speaker_contents = merge_all_speaker_content(dialog)
        pred_speaker_contents = merge_all_speaker_content(pred_dialogues)

        if not gt_speaker_contents:
            return empty_result

        # 逐说话人计算错误率
        overall_metrics, speaker_details = calculate_speaker_errors(
            gt_speaker_contents=gt_speaker_contents,
            pred_speaker_contents=pred_speaker_contents,
            speaker_mapping=speaker_mapping if speaker_mapping else {},
        )

        ch = overall_metrics["chinese"]
        en = overall_metrics["english"]
        ot = overall_metrics["other"]
        tot = overall_metrics["total"]

        primary_score = tot["error_rate"]
        reward = max(0.0, min(1.0, 1.0 - primary_score / 100.0))

        # delta_cpcer (plain CER vs cpCER 的差值)
        gt_all_content = _concat_content(dialog)
        pred_all_content = _concat_content(pred_dialogues)
        plain_cer_result = calculate_plain_cer(pred_all_content, gt_all_content)
        cpcer_result = calculate_cpcer_with_mapping(
            gt_speaker_contents=gt_speaker_contents,
            pred_speaker_contents=pred_speaker_contents,
            speaker_mapping=speaker_mapping if speaker_mapping else {},
        )
        cer_val = plain_cer_result["cer"]
        cpcer_val = cpcer_result["cer"]
        delta_cpcer = cpcer_val - cer_val

        gt_dialogues_out = [{"speaker": d.get("speaker", ""), "content": d.get("content", "")}
                            for d in dialog if isinstance(d, dict) and "speaker" in d]
        pred_dialogues_out = [{"speaker": d.get("speaker", ""), "content": d.get("content", "")}
                              for d in pred_dialogues if isinstance(d, dict)]

        return {
            "reward": reward,
            "primary_score": primary_score,
            "primary_metric": "cpper_wer_combined",
            "overall_metrics": overall_metrics,
            "chinese_chars": ch["total_chars"],
            "chinese_errors": ch["total_errors"],
            "english_words": en.get("total_words", 0),
            "english_errors": en["total_errors"],
            "other_chars": ot["total_chars"],
            "other_errors": ot["total_errors"],
            "total_errors": tot["total_errors"],
            "total_denominator": tot["total_denominator"],
            "cpPER": ch["error_rate"],
            "cpWER": en["error_rate"],
            "cpCER": cpcer_val,
            "cpcer": cpcer_val,
            "cer": cer_val,
            "delta_cpcer": delta_cpcer,
            "cpcer_chars": cpcer_result["total_chars"],
            "cpcer_errors": cpcer_result["total_errors"],
            "cer_chars": plain_cer_result["total_chars"],
            "cer_errors": plain_cer_result["total_errors"],
            "video": video_path,
            "ground_truth": gt_text,
            "pred_text": pred_text,
            "gt_dialogues": gt_dialogues_out,
            "pred_dialogues": pred_dialogues_out,
            "speaker_mapping": speaker_mapping,
        }

    async def _extract_and_match(self, gt_speech, gt_caption, pred_text, session
                                 ) -> Tuple[List[dict], Dict[str, str]]:
        msg = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT.format(
                gt_caption=gt_caption or "",
                gt_speech=json.dumps(gt_speech, ensure_ascii=False, indent=2),
                pred_text=pred_text or "",
            )},
        ]
        data = await call_api_json(msg, session, retries=5)
        if data and isinstance(data.get("dialogues"), list):
            mapping: Dict[str, str] = {}
            for item in (data.get("mapping") or []):
                if isinstance(item, dict):
                    gt_s, pred_s = item.get("gt_speaker"), item.get("pred_speaker")
                    if gt_s and pred_s:
                        mapping[gt_s] = pred_s
            return data["dialogues"], mapping
        return [], {}
