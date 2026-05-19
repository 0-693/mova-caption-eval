#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从 JSONL 每条记录的 caption 字段中删除所有 [...] 及其内容（如 [0.14]、[S01] 等）。

用法:
  python remove_caption_brackets.py --input in.jsonl --output out.jsonl
"""

import os
import re
import json
import argparse

# 匹配 [...] 及其内容
BRACKET_PATTERN = re.compile(r"\[[^\]]*\]")


def strip_brackets(text: str) -> str:
    """删除文本中所有 [...] 及其内容，多余空白压成单空格。"""
    if not isinstance(text, str) or not text:
        return text
    cleaned = re.sub(BRACKET_PATTERN, "", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def main():
    parser = argparse.ArgumentParser(
        description="删除 JSONL 中 caption 字段内的所有 [...] 及其中内容"
    )
    parser.add_argument("--input", required=True, help="输入 JSONL 路径")
    parser.add_argument("--output", required=True, help="输出 JSONL 路径")
    parser.add_argument(
        "--field",
        type=str,
        default="caption",
        help="要处理的字段名（默认: caption）",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        print(f"❌ 输入文件不存在: {args.input}")
        sys.exit(1)

    print(f"📂 输入: {args.input}")
    print(f"   处理字段: {args.field}")
    total = 0
    modified = 0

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

            if args.field in obj and isinstance(obj[args.field], str):
                old_val = obj[args.field]
                new_val = strip_brackets(old_val)
                if new_val != old_val:
                    obj[args.field] = new_val
                    modified += 1

            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")

    print(f"💾 输出: {args.output}")
    print(f"   总条数: {total}，已清理 {args.field} 中 [] 的条数: {modified}")
    print("✅ 完成")


if __name__ == "__main__":
    main()
