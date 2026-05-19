#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从「源 JSONL」按视频路径匹配，补全 MTD 结果里缺失的 caption（及可选的其他字段）。

用法:
  python fill_mtd_caption.py --input /inspire/ssd/project/video-generation/public/luoyinze/omni-eval-multitalk/data/ov3v2_filtered_video_exists-mtd2.jsonl \
    --source /inspire/ssd/project/video-generation/public/luoyinze/omni-eval-multitalk/data/ov3v2_filtered_video_exists.jsonl \
    --output /inspire/ssd/project/video-generation/public/luoyinze/omni-eval-multitalk/data/ov3v2_filtered_video_filled.jsonl

源里若没有 caption，会用 solution 作为 caption 补全（可用 --caption-key 指定优先顺序）。
"""

import os
import sys
import json
import argparse
from pathlib import Path


def _video_path(item):
    """从一条记录里取视频路径（videos[0] 或 video_path），统一为字符串便于匹配。"""
    v = item.get("videos", item.get("video_path"))
    if isinstance(v, list) and v:
        raw = v[0]
    elif isinstance(v, str):
        raw = v
    else:
        return ""
    return (raw or "").strip()


def main():
    parser = argparse.ArgumentParser(
        description="按视频路径从源 JSONL 补全 MTD 结果中的 caption（及可选字段）"
    )
    parser.add_argument("--input", required=True, help="MTD 结果 JSONL（caption 不全）")
    parser.add_argument("--source", required=True, help="源 JSONL（含 caption 或 solution）")
    parser.add_argument("--output", required=True, help="输出 JSONL 路径")
    parser.add_argument(
        "--caption-keys",
        type=str,
        default="caption,solution",
        help="源中用作 caption 的字段优先级，逗号分隔（默认: caption,solution，即用 solution 补 caption）",
    )
    parser.add_argument(
        "--copy-fields",
        type=str,
        default="solution,dialog,events,query,audios,speaker_annotation",
        help="除 caption 外从源按 videos 匹配后复制的字段，逗号分隔（默认: solution,dialog,events,query,audios,speaker_annotation）",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="若 MTD 条已有非空 caption 也覆盖；默认仅补全空 caption",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        print(f"❌ 输入文件不存在: {args.input}")
        sys.exit(1)
    if not os.path.isfile(args.source):
        print(f"❌ 源文件不存在: {args.source}")
        sys.exit(1)

    caption_keys = [k.strip() for k in args.caption_keys.split(",") if k.strip()]
    copy_extra = [k.strip() for k in args.copy_fields.split(",") if k.strip()]

    # 加载源：video_path -> record
    print(f"📂 加载源: {args.source}")
    source_by_path = {}
    with open(args.source, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                path = _video_path(rec)
                if path:
                    source_by_path[path] = rec
            except json.JSONDecodeError:
                continue
    print(f"   源内共 {len(source_by_path)} 条（按视频路径）")

    # 逐条处理 MTD 结果，补全 caption
    print(f"📂 处理: {args.input}")
    filled = 0
    overwrote = 0
    no_source = 0
    total = 0

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.input, "r", encoding="utf-8", errors="replace") as fin, open(
        args.output, "w", encoding="utf-8", errors="replace"
    ) as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                fout.write(line + "\n")
                continue

            path = _video_path(item)
            src = source_by_path.get(path) if path else None

            if src is None:
                no_source += 1
                fout.write(json.dumps(item, ensure_ascii=False) + "\n")
                continue

            # 先按 copy-fields 把源里的字段写进当前条（按 videos 匹配到的源记录）
            for key in copy_extra:
                if key in src:
                    item[key] = src[key]

            # 再补 caption：按 caption_keys 顺序取第一个非空（源无 caption 则用 solution）
            current_caption = (item.get("caption") or "").strip()
            if not current_caption or args.overwrite:
                new_caption = ""
                for key in caption_keys:
                    val = src.get(key)
                    if isinstance(val, str) and val.strip():
                        new_caption = val.strip()
                        break
                    if val is not None and not isinstance(val, str):
                        new_caption = json.dumps(val, ensure_ascii=False)
                        break
                if new_caption:
                    if current_caption and args.overwrite:
                        overwrote += 1
                    else:
                        filled += 1
                    item["caption"] = new_caption

            fout.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"💾 已写入: {args.output}")
    print()
    print("=" * 50)
    print("📊 统计:")
    print(f"  总条数: {total}")
    print(f"  本次补全 caption: {filled}")
    if args.overwrite:
        print(f"  覆盖已有 caption: {overwrote}")
    print(f"  源中无匹配: {no_source}")
    print("=" * 50)
    print("✅ 完成")


if __name__ == "__main__":
    main()
