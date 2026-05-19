#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
import sys
from typing import Any


def contains_client_error(obj: Any, needle: str = "Client Error") -> bool:
    """递归检查任意 JSON 对象（dict/list/str/num/bool/None）中是否包含指定子串。"""
    if obj is None:
        return False

    if isinstance(obj, str):
        return needle in obj

    if isinstance(obj, dict):
        for k, v in obj.items():
            if contains_client_error(k, needle) or contains_client_error(v, needle):
                return True
        return False

    if isinstance(obj, list):
        return any(contains_client_error(x, needle) for x in obj)

    # int/float/bool 等
    return False


def clean_jsonl(input_path: str, output_path: str, encoding: str = "utf-8") -> None:
    total = 0
    kept = 0
    removed = 0
    bad_json = 0
    empty_lines = 0

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    with open(input_path, "r", encoding=encoding) as fin, open(output_path, "w", encoding=encoding) as fout:
        for line_no, line in enumerate(fin, start=1):
            line = line.rstrip("\n")
            if not line.strip():
                empty_lines += 1
                continue

            total += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                bad_json += 1
                # 这里选择：坏行直接丢弃。如果你想保留坏行可改成写回原行。
                continue

            if contains_client_error(record, "Client Error"):
                removed += 1
                continue

            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            kept += 1

    print("=== 清洗完成 ===")
    print(f"输入文件: {input_path}")
    print(f"输出文件: {output_path}")
    print(f"总行数(非空): {total}")
    print(f"保留: {kept}")
    print(f"删除(含 Client Error): {removed}")
    print(f"丢弃(解析失败 JSON): {bad_json}")
    print(f"跳过(空行): {empty_lines}")


def main():
    parser = argparse.ArgumentParser(description="清洗 JSONL：删除包含 'Client Error' 的记录行")
    parser.add_argument("input", help="输入 jsonl 文件路径")
    parser.add_argument(
        "-o",
        "--output",
        help="输出 jsonl 文件路径（默认：在原文件名后加 .clean.jsonl）",
        default=None,
    )
    parser.add_argument("--encoding", default="utf-8", help="文件编码（默认 utf-8）")
    args = parser.parse_args()

    input_path = args.input
    if not os.path.isfile(input_path):
        print(f"错误：找不到文件 {input_path}", file=sys.stderr)
        sys.exit(1)

    output_path = args.output
    if output_path is None:
        base, ext = os.path.splitext(input_path)
        output_path = f"{base}.clean{ext or '.jsonl'}"

    clean_jsonl(input_path, output_path, encoding=args.encoding)


if __name__ == "__main__":
    main()
