#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
筛出 JSONL 中 events 与 dialog/dialogues 均正常提取的记录，写出干净 JSONL。

「正常」判定：
- events：存在且为非空列表，每项为非空字符串，且不含模型残留标签（如 <|...|>）
- dialog/dialogues：存在且为列表，每项为含 speaker 与 content 的字典，content 非空

用法:
  python filter_valid_events_dialog.py --input ov3v2_filtered_video_exists-mtd-refined-final.jsonl --output ov3v2_clean.jsonl
"""

import os
import sys
import json
import argparse
from typing import Any, Dict, List, Optional, Tuple


def _norm_path(p: Optional[str]) -> str:
    if p is None or not isinstance(p, str):
        return ""
    return p.strip().lstrip("file://")


def _video_key(obj: Dict[str, Any]) -> str:
    for k in ("videos", "video_path", "video"):
        v = obj.get(k)
        if v is None:
            continue
        if isinstance(v, list) and v:
            return _norm_path(v[0])
        if isinstance(v, str):
            return _norm_path(v)
    return ""


def is_valid_events(obj: Dict[str, Any]) -> Tuple[bool, str]:
    """判定 events 是否正常提取。返回 (是否有效, 原因)。"""
    if "_events_error" in obj:
        return False, "存在_events_error"
    raw = obj.get("events")
    if raw is None:
        return False, "缺少events"
    if not isinstance(raw, list):
        return False, "events非列表"
    if len(raw) == 0:
        return False, "events为空"
    for i, ev in enumerate(raw):
        if not isinstance(ev, str):
            return False, f"events[{i}]非字符串"
        if not ev.strip():
            return False, f"events[{i}]为空串"
        if "<" in ev or "|" in ev:
            return False, f"events含模型标签或非法字符"
    return True, ""


def is_valid_dialog(obj: Dict[str, Any]) -> Tuple[bool, str]:
    """判定 dialog 或 dialogues 是否正常提取。返回 (是否有效, 原因)。"""
    raw = obj.get("dialog") or obj.get("dialogues")
    if raw is None:
        return False, "缺少dialog/dialogues"
    if not isinstance(raw, list):
        return False, "dialog/dialogues非列表"
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            return False, f"dialog[{i}]非字典"
        s = item.get("speaker")
        c = item.get("content")
        if not isinstance(c, str) or not c.strip():
            return False, f"dialog[{i}]无有效content"
        if s is not None and not isinstance(s, str):
            return False, f"dialog[{i}]的speaker类型异常"
    return True, ""


def main():
    parser = argparse.ArgumentParser(
        description="筛出 events 与 dialog/dialogues 均正常提取的记录，输出干净 JSONL"
    )
    parser.add_argument("--input", required=True, help="输入 JSONL 路径")
    parser.add_argument("--output", required=True, help="输出干净 JSONL 路径")
    parser.add_argument(
        "--min-events",
        type=int,
        default=1,
        help="events 最少条数（默认 1）",
    )
    parser.add_argument(
        "--min-dialog",
        type=int,
        default=1,
        help="dialog 最少条数（默认 1），0 表示不要求有对话",
    )
    parser.add_argument(
        "--normalize-dialog-key",
        action="store_true",
        help="输出时统一为 dialog 键（若原为 dialogues 则复制为 dialog 并保留 dialogues）",
    )
    parser.add_argument(
        "--drop-extra",
        type=str,
        default="",
        help="输出时删除的额外键，逗号分隔（如 _line_index,_events_error）",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        print(f"❌ 输入文件不存在: {args.input}")
        sys.exit(1)

    drop_keys = [k.strip() for k in args.drop_extra.split(",") if k.strip()]
    total = 0
    kept = 0
    fail_events = 0
    fail_dialog = 0
    reasons: Dict[str, int] = {}

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.input, "r", encoding="utf-8", errors="replace") as fin, open(
        args.output, "w", encoding="utf-8", errors="replace"
    ) as fout:
        for line_num, line in enumerate(fin, 1):
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"⚠️ 第 {line_num} 行 JSON 解析失败: {e}")
                continue

            ok_ev, reason_ev = is_valid_events(obj)
            ok_dg, reason_dg = is_valid_dialog(obj)

            if not ok_ev:
                fail_events += 1
                reasons[reason_ev] = reasons.get(reason_ev, 0) + 1
            if not ok_dg:
                fail_dialog += 1
                reasons[reason_dg] = reasons.get(reason_dg, 0) + 1

            # 数量门槛
            if ok_ev and args.min_events > 0:
                ev_list = obj.get("events") or []
                if len(ev_list) < args.min_events:
                    ok_ev = False
                    reasons["events条数不足"] = reasons.get("events条数不足", 0) + 1
            if ok_dg and args.min_dialog > 0:
                dg_list = obj.get("dialog") or obj.get("dialogues") or []
                if len(dg_list) < args.min_dialog:
                    ok_dg = False
                    reasons["dialog条数不足"] = reasons.get("dialog条数不足", 0) + 1

            if not (ok_ev and ok_dg):
                continue

            out = dict(obj)
            for k in drop_keys:
                out.pop(k, None)
            if args.normalize_dialog_key and "dialog" not in out and "dialogues" in out:
                out["dialog"] = out["dialogues"]
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
            kept += 1

    print(f"📂 输入: {args.input}")
    print(f"💾 输出: {args.output}")
    print()
    print("=" * 50)
    print("📊 统计:")
    print(f"  总条数: {total}")
    print(f"  保留（events + dialog 均正常）: {kept}")
    print(f"  筛除: {total - kept}")
    if reasons:
        print("  筛除原因分布:")
        for r, c in sorted(reasons.items(), key=lambda x: -x[1]):
            print(f"    - {r}: {c}")
    print("=" * 50)
    print("✅ 完成")


if __name__ == "__main__":
    main()
