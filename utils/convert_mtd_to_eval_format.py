#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将 MTD API 输出的 JSONL 转为评测脚本所需格式。
每条输出包含: video_path（或 videos）、annotation（来自 asr 或 mtd_transcription.full_text），
供 eval-gpt-oss-talk-cpper、eval-gpt-oss-event-v2、eval-gpt-oss-redundancy-v1 等使用。
"""

import json
import sys
from pathlib import Path


def _get_video_path(obj):
    """从一条记录中提取视频路径（字符串）。"""
    for key in ("video_path", "videos", "video", "path", "file_path", "file_url"):
        v = obj.get(key)
        if isinstance(v, list) and v:
            return v[0] if isinstance(v[0], str) else None
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def convert_mtd_to_eval_format(input_jsonl: str, output_jsonl: str) -> None:
    """
    读取 MTD 输出 JSONL，写出带 video_path + annotation 的 JSONL。
    annotation 优先用 mtd_transcription.full_text，否则 asr。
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
            # 预测文本：MTD 给出的是转录，用作 caption/annotation
            mt = obj.get("mtd_transcription") or {}
            if isinstance(mt, dict) and mt.get("full_text"):
                text = mt["full_text"]
            else:
                text = obj.get("asr") or ""
            out = {"video_path": vp, "annotation": text}
            # 保留原字段便于与 GT 对齐（可选）
            if "videos" in obj:
                out["videos"] = obj["videos"]
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
            count += 1
    print(f"✅ 已转换 {count} 条 -> {output_jsonl}")


def main():
    if len(sys.argv) < 3:
        print("用法: python convert_mtd_to_eval_format.py <MTD输出.jsonl> <评测格式输出.jsonl>")
        sys.exit(1)
    convert_mtd_to_eval_format(sys.argv[1], sys.argv[2])


if __name__ == "__main__":
    main()

