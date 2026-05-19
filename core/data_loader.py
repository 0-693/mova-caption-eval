#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统一数据加载器 - 对齐 pred JSONL 与 gt JSONL，输出标准化格式
"""

import os
import re
import json
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any

logger = logging.getLogger("data_loader")

# 移除 <think>...</think> 内容
THINK_PATTERN = re.compile(r"<think>[\s\S]*?</think>", flags=re.IGNORECASE)
THINK_PATTERN_ALT = re.compile(r"<think[^>]*>[\s\S]*?</think>", flags=re.IGNORECASE)


def _strip_think(text: Optional[str]) -> Optional[str]:
    """移除 <think>...</think> 或 <think ...>...</think> 内容"""
    if not text or not isinstance(text, str):
        return text
    s = re.sub(THINK_PATTERN, "", text)
    s = re.sub(THINK_PATTERN_ALT, "", s)
    s = re.split(r"<think[^>]*>", s, flags=re.IGNORECASE)[0]
    return s.strip() if s else ""


def _normalize_path(v: Optional[str]) -> Optional[str]:
    if not v or not isinstance(v, str) or not v.strip():
        return None
    s = v.strip()
    if s.startswith("file://"):
        s = s[7:]
    try:
        s = os.path.normpath(os.path.abspath(s))
    except Exception:
        pass
    return s if s else None


def _extract_video_path(d: dict) -> Optional[str]:
    """从 JSON 行中提取视频路径"""
    for key in ["video_path", "videos", "video", "id", "file_url", "file_path", "path"]:
        vp = d.get(key)
        if vp:
            if isinstance(vp, list) and vp:
                vp = vp[0]
            if isinstance(vp, str) and vp.strip():
                return _normalize_path(vp)
    return None


def _extract_text(d: dict, keys: Optional[List[str]] = None) -> Optional[str]:
    """从 JSON 行中提取文本（预测或 caption）"""
    if keys is None:
        keys = [
            "inference_result", "generated_text", "annotation", "pred",
            "answer", "text", "caption", "output", "generated", "response"
        ]
    for k in keys:
        v = d.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
        elif isinstance(v, list) and v:
            for item in v:
                if isinstance(item, str) and item.strip():
                    return item.strip()
    return None


def load_jsonl(path: str) -> List[dict]:
    """加载 JSONL 文件"""
    items = []
    if not os.path.exists(path):
        logger.warning(f"文件不存在: {path}")
        return items
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("//") or line.startswith("#"):
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return items


def load_ground_truth(gt_path: str) -> Tuple[Dict[str, dict], Dict[str, dict]]:
    """
    加载 GT 文件，返回 (by_path, by_base)
    每个 payload 包含: caption, events, dialog, speaker_annotation
    """
    by_path: Dict[str, dict] = {}
    by_base: Dict[str, dict] = {}
    if not os.path.exists(gt_path):
        return by_path, by_base

    items = load_jsonl(gt_path)
    caption_keys = ["caption", "ground_truth", "solution", "text"]

    for obj in items:
        vp = _extract_video_path(obj)
        base_key = None
        if not vp:
            for k in ("filename", "file_name", "video_name", "name", "base", "basename"):
                v = obj.get(k)
                if isinstance(v, str) and v.strip():
                    base_key = os.path.basename(v.strip())
                    break

        caption = _extract_text(obj, caption_keys)
        if caption is None:
            caption = ""

        # events: 预提取的 GT 事件列表
        events = obj.get("events")
        if not isinstance(events, list):
            events = []

        # dialog/dialogues: 对话列表 [{"speaker": "...", "content": "..."}]
        speech = obj.get("speech", obj.get("dialog", obj.get("dialogues", [])))
        if not isinstance(speech, list):
            speech = []
        valid_speech = [
            item for item in speech
            if isinstance(item, dict) and "speaker" in item and "content" in item
        ]

        # speaker_annotation: 是否有有效对话
        speaker_annotation = len(valid_speech) > 0

        payload = {
            "caption": caption,
            "events": events,
            "dialog": valid_speech,
            "speaker_annotation": speaker_annotation,
        }

        if vp:
            by_path[vp] = payload
            base = os.path.basename(vp)
            if base not in by_base:
                by_base[base] = payload
        elif base_key:
            by_base[base_key] = payload

    logger.info(f"GT 加载完成: 路径匹配 {len(by_path)} 条, 文件名匹配 {len(by_base)} 条")
    return by_path, by_base


def load_predictions(pred_path: str) -> List[dict]:
    """加载预测文件，返回 [{path, base, text}, ...]"""
    recs = []
    skipped_status = skipped_no_path = skipped_no_text = 0
    items = load_jsonl(pred_path)

    for obj in items:
        st = str(obj.get("status", "")).lower()
        if st and any(bad in st for bad in ("fail", "error")):
            skipped_status += 1
            continue

        meta = obj.get("meta") if isinstance(obj.get("meta"), dict) else None
        final = obj.get("final") or (meta.get("final") if meta else None)
        if isinstance(final, dict):
            st2 = str(final.get("status", "")).lower()
            if st2 and any(bad in st2 for bad in ("fail", "error")):
                skipped_status += 1
                continue

        vp = _extract_video_path(obj)
        if not vp:
            skipped_no_path += 1
            continue

        txt_raw = _extract_text(obj)
        txt = _strip_think(txt_raw) if txt_raw else None
        if not txt:
            skipped_no_text += 1
            continue

        recs.append({"path": vp, "base": os.path.basename(vp), "text": txt})

    logger.info(
        f"预测加载完成: 有效={len(recs)} | "
        f"跳过(状态)={skipped_status} | 跳过(无路径)={skipped_no_path} | 跳过(无文本)={skipped_no_text}"
    )
    return recs


def load_aligned_data(
    pred_path: str,
    gt_path: str,
) -> Tuple[List[str], List[str], Dict[str, List]]:
    """
    加载并对齐 pred 与 gt 数据
    
    Args:
        pred_path: 预测 JSONL 路径
        gt_path: GT JSONL 路径
        
    Returns:
        (completions, solution, extra_fields)
        - completions: 预测文本列表
        - solution: GT caption 列表
        - extra_fields: dict, 如 {"dialog": [...], "events": [...], "speaker_annotation": [...]}
    """
    gt_by_path, gt_by_base = load_ground_truth(gt_path)
    pred_recs = load_predictions(pred_path)

    completions = []
    solution = []
    extra: Dict[str, List] = {
        "dialog": [],
        "events": [],
        "speaker_annotation": [],
        "video_path": [],
    }

    for r in pred_recs:
        payload = gt_by_path.get(r["path"]) or gt_by_base.get(r["base"])
        if not payload:
            continue

        completions.append(r["text"])
        solution.append(payload["caption"])
        extra["dialog"].append(payload["dialog"])
        extra["events"].append(payload["events"])
        extra["speaker_annotation"].append(payload["speaker_annotation"])
        extra["video_path"].append(r["path"])

    logger.info(f"对齐完成: {len(completions)} 个样本")
    return completions, solution, extra
