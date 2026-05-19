#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""共享 I/O 工具：JSONL 加载/保存、字段提取"""

import os
import json
from typing import List, Dict, Any, Optional


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8-sig") as f:
        for ln, line in enumerate(f, 1):
            s = line.strip()
            if not s or s.startswith("//") or s.startswith("#"):
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError:
                continue
    return rows


def save_jsonl(path: str, items: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def append_jsonl(path: str, item: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")


def pick_caption(item: dict) -> str:
    for key in ("caption", "solution", "ground_truth", "text"):
        v = item.get(key)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def pick_video_path(item: dict) -> str:
    for key in ("video_path", "videos", "video", "file_url", "file_path", "path"):
        v = item.get(key)
        if isinstance(v, list) and v:
            v = v[0]
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def normalize_path(p: str) -> str:
    if not p:
        return p
    if p.startswith("file://"):
        p = p[7:]
    return os.path.normpath(os.path.abspath(p))


def key_from_item(item: dict) -> str:
    vp = pick_video_path(item)
    return normalize_path(vp) if vp else ""
