#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将 Gemini3 推理输出的 JSONL 转为评测脚本所需格式。
每条输出包含: video_path、annotation（= gemini3pro_caption），
供 eval-gpt-oss-talk-cpper、eval-gpt-oss-event-v2、eval-gpt-oss-redundancy-v1 等使用。
"""

import json
import sys
from pathlib import Path


def _get_video_path(obj):
    """从一条记录中提取视频路径（字符串）。与 new-data 一致：优先 videos 再 video_path。"""
    for key in ("videos", "video_path", "video", "path", "file_path", "file_url"):
        v = obj.get(key)
        if isinstance(v, list) and v and isinstance(v[0], str):
            return v[0].strip()
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def convert_gemini3_to_eval_format(input_jsonl: str, output_jsonl: str) -> None:
    """
    读取 Gemini3 输出 JSONL，写出带 video_path + annotation 的 JSONL。
    annotation = gemini3pro_caption。
    """
    count = 0
    with open(input_jsonl, "r", encoding="utf-8") as fin, \
         open(output_jsonl, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            vp = _get_video_path(obj)
            if not vp:
                continue
            caption = obj.get("gemini3pro_caption") or obj.get("caption") or ""
            if not isinstance(caption, str):
                caption = ""
            # 与 MTD 转换一致：必写 video_path + annotation，并始终写 videos 便于评测脚本按路径匹配
            out = {"video_path": vp, "annotation": caption, "videos": obj.get("videos") if isinstance(obj.get("videos"), list) else [vp]}
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
            count += 1
    print(f"✅ 已转换 {count} 条 -> {output_jsonl}")


def main():
    if len(sys.argv) < 3:
        print("用法: python convert_gemini3_to_eval_format.py <Gemini3输出.jsonl> <评测格式输出.jsonl>")
        sys.exit(1)
    convert_gemini3_to_eval_format(sys.argv[1], sys.argv[2])


if __name__ == "__main__":
    main()

