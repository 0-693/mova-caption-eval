#!/usr/bin/env python3
"""
检查 JSONL 中每条记录的 videos 字段对应的视频文件是否存在，
过滤掉视频不存在的记录，将过滤后的数据保存到新的 JSONL 文件。
"""

import json
import os
import argparse
from pathlib import Path
from tqdm import tqdm


def get_videos_from_record(record):
    """
    从单条记录中获取 videos 字段（可能是列表或单个路径）
    
    Returns:
        list: 视频路径列表，若无则返回空列表
    """
    videos = record.get("videos")
    if videos is None:
        return []
    if isinstance(videos, list):
        return [v for v in videos if isinstance(v, str) and v.strip()]
    if isinstance(videos, str) and videos.strip():
        return [videos.strip()]
    return []


def all_videos_exist(video_paths):
    """检查列表中所有视频路径是否都存在"""
    if not video_paths:
        return False
    for path in video_paths:
        if not os.path.isfile(path):
            return False
    return True


def filter_jsonl_by_video_exists(input_jsonl, output_jsonl):
    """
    读取 input_jsonl，只保留 videos 中所有视频文件都存在的记录，写入 output_jsonl。
    
    Args:
        input_jsonl: 输入 JSONL 路径
        output_jsonl: 输出 JSONL 路径（过滤后）
    """
    if not os.path.exists(input_jsonl):
        print(f"错误: 输入文件不存在: {input_jsonl}")
        return
    
    # 统计
    total = 0
    kept = 0
    dropped = 0
    no_videos = 0
    dropped_paths = []  # 记录被丢弃的路径（便于排查）

    input_path = Path(input_jsonl)
    output_path = Path(output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(input_jsonl, "r", encoding="utf-8") as fin, \
         open(output_jsonl, "w", encoding="utf-8") as fout:

        lines = fin.readlines()

        for idx, line in enumerate(tqdm(lines, desc="检查视频存在性")):
            line = line.strip()
            if not line:
                continue

            total += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"警告: 第 {idx + 1} 行 JSON 解析失败: {e}")
                dropped += 1
                continue

            video_paths = get_videos_from_record(record)

            if not video_paths:
                no_videos += 1
                dropped += 1
                continue

            if not all_videos_exist(video_paths):
                dropped += 1
                for p in video_paths:
                    if not os.path.isfile(p):
                        dropped_paths.append((idx + 1, p))
                continue

            # 所有视频都存在，保留
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            kept += 1

    # 打印统计
    print("\n" + "=" * 60)
    print("过滤结果统计")
    print("=" * 60)
    print(f"总记录数:     {total}")
    print(f"保留记录数:   {kept}")
    print(f"丢弃记录数:   {dropped}")
    print(f"  - 无 videos 字段: {no_videos}")
    print(f"  - 视频文件不存在: {dropped - no_videos}")
    print(f"\n输出文件: {output_jsonl}")

    if dropped_paths:
        print(f"\n前 10 个不存在的视频路径示例:")
        for line_no, path in dropped_paths[:10]:
            print(f"  行 {line_no}: {path}")
        if len(dropped_paths) > 10:
            print(f"  ... 共 {len(dropped_paths)} 个不存在的路径")

    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="检查 JSONL 中 videos 对应文件是否存在，过滤后写入新文件"
    )
    parser.add_argument(
        "-i", "--input",
        required=True,
        help="输入 JSONL 文件路径",
    )
    parser.add_argument(
        "-o", "--output",
        required=True,
        help="输出 JSONL 文件路径（仅保留视频存在的记录）",
    )
    args = parser.parse_args()
    filter_jsonl_by_video_exists(args.input, args.output)


if __name__ == "__main__":
    main()
