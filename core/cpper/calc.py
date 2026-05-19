#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cpPER/cpWER/cpCER 计算逻辑
对齐参考实现 eval-gpt-oss-talk-cpper-v2.py：
  - 合并所有同一说话人内容（非仅连续）
  - 逐说话人语言检测 → 选择对应指标
  - 额外 pred speaker 计为插入错误
"""

import re
from typing import List, Dict, Any, Tuple, Optional
from collections import OrderedDict

try:
    from pypinyin import lazy_pinyin, Style
    HAS_PYPINYIN = True
except ImportError:
    HAS_PYPINYIN = False

try:
    import Levenshtein
    HAS_LEVENSHTEIN = True
except ImportError:
    HAS_LEVENSHTEIN = False


# ======================== 基础工具 ========================

def _levenshtein_distance(s1: str, s2: str) -> int:
    if HAS_LEVENSHTEIN:
        return Levenshtein.distance(s1, s2)
    if len(s1) < len(s2):
        return _levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]


def text_to_pinyin(text: str) -> str:
    if not HAS_PYPINYIN:
        return text
    result = []
    for char in text:
        if '\u4e00' <= char <= '\u9fff':
            pinyin = lazy_pinyin(char, style=Style.NORMAL)
            result.append(pinyin[0] if pinyin else char)
        else:
            result.append(char)
    return ''.join(result).lower()


def normalize_text(text: str) -> str:
    """移除标点符号和空格，只保留中文字符、英文字母、数字"""
    return re.sub(r'[^\u4e00-\u9fffa-zA-Z0-9]', '', text).lower()


def normalize_text_for_wer(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r'[^\u4e00-\u9fffa-zA-Z0-9\s]', ' ', text)
    return [w for w in text.split() if w]


def normalize_text_for_cer(text: str) -> str:
    return re.sub(r'[^\u4e00-\u9fffa-zA-Z0-9]', '', text)


def word_error_rate(ref_words: List[str], hyp_words: List[str]) -> int:
    d = [[0] * (len(hyp_words) + 1) for _ in range(len(ref_words) + 1)]
    for i in range(len(ref_words) + 1):
        d[i][0] = i
    for j in range(len(hyp_words) + 1):
        d[0][j] = j
    for i in range(1, len(ref_words) + 1):
        for j in range(1, len(hyp_words) + 1):
            if ref_words[i-1] == hyp_words[j-1]:
                d[i][j] = d[i-1][j-1]
            else:
                d[i][j] = min(d[i-1][j-1] + 1, d[i][j-1] + 1, d[i-1][j] + 1)
    return d[len(ref_words)][len(hyp_words)]


def detect_language(text: str) -> str:
    """检测文本主要语言: 'chinese', 'english', 'other'"""
    if not text:
        return 'other'
    chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
    english_chars = len(re.findall(r'[a-zA-Z]', text))
    total = len(text.strip())
    if total == 0:
        return 'other'
    chinese_ratio = chinese_chars / total
    english_ratio = english_chars / total
    if chinese_ratio > 0.3:
        return 'chinese'
    elif english_ratio > 0.5:
        return 'english'
    return 'other'


# ======================== 对话工具 ========================

def dialogues_to_formatted_text(dialogues: List[dict]) -> str:
    """将对话列表转换为 [S1] xxx [S2] yyy 格式"""
    if not dialogues:
        return ""
    speaker_to_id = {}
    result = []
    for d in dialogues:
        if isinstance(d, dict):
            speaker = d.get("speaker", "")
            content = d.get("content", "")
        else:
            speaker = getattr(d, "speaker", "")
            content = getattr(d, "content", "")
        if speaker not in speaker_to_id:
            speaker_to_id[speaker] = f"S{len(speaker_to_id) + 1}"
        result.append(f"[{speaker_to_id[speaker]}] {content}")
    return " ".join(result)


def split_by_speaker(formatted_text: str) -> List[Tuple[str, str]]:
    """拆分 [S1] xxx [S2] yyy 格式的文本，合并连续同一说话人"""
    pattern = r'\[([^\]]+)\]\s*([^\[]*)'
    matches = re.findall(pattern, formatted_text)
    merged = []
    for speaker, content in matches:
        speaker = speaker.strip()
        content = content.strip()
        if merged and merged[-1][0] == speaker:
            prev = merged[-1][1]
            merged[-1] = (speaker, (prev + " " + content) if prev and content else (prev or content))
        else:
            merged.append((speaker, content))
    return [(s, c) for s, c in merged if c]


def merge_all_speaker_content(dialogues: list) -> "OrderedDict[str, str]":
    """
    合并所有同一说话人的内容（不限于连续），保持首次出现顺序。
    与参考代码 merge_consecutive_speakers() 对齐。
    dialogues: [{"speaker": ..., "content": ...}, ...] 或 Dialogue 对象列表
    """
    merged: OrderedDict[str, str] = OrderedDict()
    for d in dialogues:
        if isinstance(d, dict):
            speaker = d.get("speaker", "")
            content = (d.get("content", "") or "").strip()
        else:
            speaker = getattr(d, "speaker", "")
            content = (getattr(d, "content", "") or "").strip()
        if not content:
            continue
        if speaker not in merged:
            merged[speaker] = content
        else:
            merged[speaker] = (merged[speaker].rstrip() + " " + content.lstrip()).strip()
    return merged


# ======================== 逐说话人错误率计算 ========================

def calculate_speaker_errors(
    gt_speaker_contents: "OrderedDict[str, str]",
    pred_speaker_contents: "OrderedDict[str, str]",
    speaker_mapping: Dict[str, str],
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """
    按说话人一对一计算错误率（对齐 eval-gpt-oss-talk-cpper-v2.py）。
    逐说话人检测语言 → Chinese: cpPER, English: cpWER, Other: cpCER。
    额外 pred speaker（未映射）的内容全部计为插入错误。

    Returns:
        (overall_metrics, speaker_details)
    """
    speaker_details: Dict[str, Dict[str, Any]] = {}

    total_chinese_chars = total_chinese_errors = 0
    total_english_words = total_english_errors = 0
    total_other_chars = total_other_errors = 0

    for gt_speaker, gt_content in gt_speaker_contents.items():
        pred_speaker = speaker_mapping.get(gt_speaker)
        pred_content = pred_speaker_contents.get(pred_speaker, "") if pred_speaker else ""

        language = detect_language(gt_content)

        gt_normalized = normalize_text(gt_content)
        pred_normalized = normalize_text(pred_content)

        detail: Dict[str, Any] = {
            "gt_speaker": gt_speaker,
            "pred_speaker": pred_speaker,
            "language": language,
        }

        if language == 'chinese':
            gt_pinyin = text_to_pinyin(gt_normalized)
            pred_pinyin = text_to_pinyin(pred_normalized)
            total_c = len(gt_pinyin)
            errors = _levenshtein_distance(pred_pinyin, gt_pinyin)
            detail.update({"metric": "cpPER" if HAS_PYPINYIN else "cpCER",
                           "total_chars": total_c, "errors": errors,
                           "error_rate": 100.0 * errors / total_c if total_c > 0 else 0.0})
            total_chinese_chars += total_c
            total_chinese_errors += errors

        elif language == 'english':
            gt_words = [w.lower() for w in normalize_text_for_wer(gt_content)]
            pred_words = [w.lower() for w in normalize_text_for_wer(pred_content)]
            total_w = len(gt_words)
            errors = word_error_rate(gt_words, pred_words)
            detail.update({"metric": "cpWER",
                           "total_words": total_w, "errors": errors,
                           "error_rate": 100.0 * errors / total_w if total_w > 0 else 0.0})
            total_english_words += total_w
            total_english_errors += errors

        else:
            total_c = len(gt_normalized)
            errors = _levenshtein_distance(pred_normalized, gt_normalized)
            detail.update({"metric": "cpCER",
                           "total_chars": total_c, "errors": errors,
                           "error_rate": 100.0 * errors / total_c if total_c > 0 else 0.0})
            total_other_chars += total_c
            total_other_errors += errors

        speaker_details[gt_speaker] = detail

    # 额外 pred speaker（未映射到任何 GT speaker）→ 插入错误
    mapped_pred_speakers = set(speaker_mapping.values()) if speaker_mapping else set()
    for pred_speaker, pred_content in pred_speaker_contents.items():
        if pred_speaker in mapped_pred_speakers:
            continue
        pred_content = (pred_content or "").strip()
        if not pred_content:
            continue
        language = detect_language(pred_content)
        if language == 'chinese':
            pred_norm = text_to_pinyin(normalize_text(pred_content))
            total_chinese_errors += len(pred_norm)
        elif language == 'english':
            pred_words = [w.lower() for w in normalize_text_for_wer(pred_content)]
            total_english_errors += len(pred_words)
        else:
            pred_norm = normalize_text(pred_content)
            total_other_errors += len(pred_norm)
        speaker_details[f"__extra_pred__:{pred_speaker}"] = {
            "gt_speaker": None, "pred_speaker": pred_speaker,
            "language": language, "insertion_only": True,
        }

    total_errors = total_chinese_errors + total_english_errors + total_other_errors
    total_denominator = total_chinese_chars + total_english_words + total_other_chars
    total_error_rate = 100.0 * total_errors / total_denominator if total_denominator > 0 else 0.0

    overall_metrics = {
        "chinese": {
            "metric": "cpPER" if HAS_PYPINYIN else "cpCER",
            "total_chars": total_chinese_chars,
            "total_errors": total_chinese_errors,
            "error_rate": 100.0 * total_chinese_errors / total_chinese_chars if total_chinese_chars > 0 else 0.0,
        },
        "english": {
            "metric": "cpWER",
            "total_words": total_english_words,
            "total_errors": total_english_errors,
            "error_rate": 100.0 * total_english_errors / total_english_words if total_english_words > 0 else 0.0,
        },
        "other": {
            "metric": "cpCER",
            "total_chars": total_other_chars,
            "total_errors": total_other_errors,
            "error_rate": 100.0 * total_other_errors / total_other_chars if total_other_chars > 0 else 0.0,
        },
        "total": {
            "total_errors": total_errors,
            "total_denominator": total_denominator,
            "error_rate": total_error_rate,
        },
    }

    return overall_metrics, speaker_details


# ======================== 旧接口保留（plain CER 仍用于 delta_cpcer） ========================

def calculate_plain_cer(pred_text: str, ref_text: str) -> Dict[str, Any]:
    """CER: 不做说话人对齐，直接比较全文"""
    ref_norm = normalize_text_for_cer(ref_text)
    pred_norm = normalize_text_for_cer(pred_text)
    if not ref_norm:
        return {'cer': 0.0, 'total_chars': 0, 'total_errors': 0}
    total_chars = len(ref_norm)
    total_errors = _levenshtein_distance(pred_norm, ref_norm) if pred_norm else total_chars
    cer = 100.0 * total_errors / total_chars
    return {'cer': cer, 'total_chars': total_chars, 'total_errors': total_errors}


def calculate_cpcer_with_mapping(
    gt_speaker_contents: "OrderedDict[str, str]",
    pred_speaker_contents: "OrderedDict[str, str]",
    speaker_mapping: Dict[str, str],
) -> Dict[str, Any]:
    """
    计算说话人约束下的 cpCER（跨语言统一字符级）。

    规则：
    - 对每个 GT speaker，按照 mapping 找 pred speaker；若无 mapping 且同名 pred speaker 存在，则回退同名匹配。
    - 分母为 GT 总字符数（归一化后）。
    - 额外 pred speaker（未被映射）内容作为插入错误计入分子，不计入分母。
    """
    total_chars = 0
    total_errors = 0

    mapped_pred_speakers = set()

    for gt_speaker, gt_content in gt_speaker_contents.items():
        pred_speaker = speaker_mapping.get(gt_speaker)
        if not pred_speaker and gt_speaker in pred_speaker_contents:
            pred_speaker = gt_speaker
        if pred_speaker:
            mapped_pred_speakers.add(pred_speaker)

        pred_content = pred_speaker_contents.get(pred_speaker, "") if pred_speaker else ""

        gt_norm = normalize_text_for_cer(gt_content)
        pred_norm = normalize_text_for_cer(pred_content)
        if not gt_norm:
            continue

        total_chars += len(gt_norm)
        if pred_norm:
            total_errors += _levenshtein_distance(pred_norm, gt_norm)
        else:
            total_errors += len(gt_norm)

    for pred_speaker, pred_content in pred_speaker_contents.items():
        if pred_speaker in mapped_pred_speakers:
            continue
        pred_norm = normalize_text_for_cer(pred_content or "")
        if pred_norm:
            total_errors += len(pred_norm)

    cpcer = 100.0 * total_errors / total_chars if total_chars > 0 else 0.0
    return {"cer": cpcer, "total_chars": total_chars, "total_errors": total_errors}
