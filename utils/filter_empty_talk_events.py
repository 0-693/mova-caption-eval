#!/usr/bin/env python3
"""
过滤掉 talk_events 为空的记录

使用方法:
python utlis/filter_empty_talk_events.py <输入文件> [输出文件]

示例:
python utlis/filter_empty_talk_events.py data/ov3v2_cleaned_talk_events.jsonl
python utlis/filter_empty_talk_events.py data/ov3v2_cleaned_talk_events.jsonl data/ov3v2_cleaned_talk_events_filtered.jsonl
"""

import json
import sys
from pathlib import Path


def filter_empty_talk_events(input_file: str, output_file: str = None):
    """过滤掉 talk_events 为空的记录"""
    
    if output_file is None:
        # 默认输出文件名：在原文件名后加 _filtered
        input_path = Path(input_file)
        output_file = str(input_path.parent / f"{input_path.stem}_filtered{input_path.suffix}")
    
    print(f"输入文件: {input_file}")
    print(f"输出文件: {output_file}")
    print("="*60)
    
    # 读取并过滤
    total_count = 0
    empty_count = 0
    valid_records = []
    
    with open(input_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            
            try:
                record = json.loads(line)
                total_count += 1
                
                # 检查 talk_events 是否为空
                talk_events = record.get('talk_events', [])
                if not talk_events or (isinstance(talk_events, list) and len(talk_events) == 0):
                    empty_count += 1
                    continue
                
                valid_records.append(record)
                
            except Exception as e:
                print(f"⚠️ 第 {line_num} 行解析失败: {e}")
                continue
    
    # 保存结果
    with open(output_file, 'w', encoding='utf-8') as f:
        for record in valid_records:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
    
    # 统计信息
    valid_count = len(valid_records)
    print(f"\n总记录数: {total_count}")
    print(f"空 talk_events 记录数: {empty_count} ({empty_count/total_count*100:.1f}%)")
    print(f"保留记录数: {valid_count} ({valid_count/total_count*100:.1f}%)")
    print(f"\n✅ 已保存到: {output_file}")


def main():
    if len(sys.argv) < 2:
        print("用法: python utlis/filter_empty_talk_events.py <输入文件> [输出文件]")
        print("示例1: python utlis/filter_empty_talk_events.py data/ov3v2_cleaned_talk_events.jsonl")
        print("示例2: python utlis/filter_empty_talk_events.py data/ov3v2_cleaned_talk_events.jsonl data/output.jsonl")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None
    
    filter_empty_talk_events(input_file, output_file)


if __name__ == "__main__":
    main()
