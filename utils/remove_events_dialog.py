#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从 JSONL 每条记录中删除 events 和 dialog 字段（键与值一并移除）。

用法:
  python remove_events_dialog.py --input in.jsonl --output out.jsonl
"""

import os
import sys
import json
import argparse


def main():
    parser = argparse.ArgumentParser(
        description="删除 JSONL 每条记录中的 events 和 dialog 字段"
    )
    parser.add_argument("--input", required=True, help="输入 JSONL 路径")
    parser.add_argument("--output", required=True, help="输出 JSONL 路径")
    parser.add_argument(
        "--fields",
        type=str,
        default="events,dialog",
        help="要删除的字段，逗号分隔（默认: events,dialog）",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        print(f"❌ 输入文件不存在: {args.input}")
        sys.exit(1)

    fields_to_remove = [k.strip() for k in args.fields.split(",") if k.strip()]
    if not fields_to_remove:
        print("❌ --fields 至少指定一个字段名")
        sys.exit(1)

    print(f"📂 输入: {args.input}")
    print(f"   删除字段: {fields_to_remove}")
    total = 0
    removed_count = 0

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
                fout.write(line + "\n")
                continue

            for key in fields_to_remove:
                if key in obj:
                    del obj[key]
                    removed_count += 1

            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")

    print(f"💾 输出: {args.output}")
    print(f"   总条数: {total}")
    print("✅ 完成")


if __name__ == "__main__":
    main()
