#!/usr/bin/env python3
"""
将视频描述格式从 caption 格式转换为 query-solution 格式
并使用 ffmpeg 提取音频
"""

import json
import os
import subprocess
import hashlib
import re
from pathlib import Path
from tqdm import tqdm
import argparse


def detect_language(text):
    """
    检测文本主要语言
    
    Args:
        text: 要检测的文本
        
    Returns:
        str: 'chinese' 或 'english'
    """
    if not text:
        return 'chinese'  # 默认中文
    
    # 统计中文字符数量
    chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
    # 统计英文字符数量（字母）
    english_chars = len(re.findall(r'[a-zA-Z]', text))
    
    total_chars = len(text.strip())
    if total_chars == 0:
        return 'chinese'
    
    chinese_ratio = chinese_chars / total_chars
    
    # 如果中文字符占比超过 10%，认为是中文
    if chinese_ratio > 0.1:
        return 'chinese'
    else:
        return 'english'


def extract_metadata_from_bangumi(metadata_str):
    """
    从 Bangumi 元数据字符串中提取 name 和 name_cn
    
    Args:
        metadata_str: 格式如 'Bangumi 元数据：{"bangumi_id": "3643", "name": "...", "name_cn": "..."}'
        
    Returns:
        str: 拼接后的 metadata，如 "こんにちは アン ～Before Green Gables 你好 安妮"
             如果解析失败返回空字符串
    """
    if not metadata_str:
        return ""
    
    try:
        # 提取 JSON 部分
        json_match = re.search(r'\{.*\}', metadata_str)
        if not json_match:
            return ""
        
        json_str = json_match.group()
        data = json.loads(json_str)
        
        # 提取 name 和 name_cn
        name = data.get('name', '')
        name_cn = data.get('name_cn', '')
        
        # 拼接
        if name and name_cn:
            return f"{name} {name_cn}"
        elif name:
            return name
        elif name_cn:
            return name_cn
        else:
            return ""
            
    except (json.JSONDecodeError, Exception) as e:
        print(f"警告: 解析 metadata 失败: {e}")
        return ""


def generate_audio_filename(video_path):
    """根据视频路径生成唯一的音频文件名"""
    # 使用视频文件名 + 哈希的方式生成唯一标识
    video_name = Path(video_path).stem
    hash_suffix = hashlib.md5(video_path.encode()).hexdigest()[:8]
    return f"{video_name}_{hash_suffix}.wav"


def extract_audio_with_ffmpeg(video_path, audio_output_path):
    """
    使用 ffmpeg 从视频中提取音频
    
    Args:
        video_path: 视频文件路径
        audio_output_path: 音频输出路径
        
    Returns:
        bool: 是否成功提取
    """
    try:
        # 检查视频文件是否存在
        if not os.path.exists(video_path):
            print(f"警告: 视频文件不存在: {video_path}")
            return False
        
        # 创建输出目录（如果不存在）
        os.makedirs(os.path.dirname(audio_output_path), exist_ok=True)
        
        # 如果音频文件已存在，跳过
        if os.path.exists(audio_output_path):
            # print(f"音频已存在，跳过: {audio_output_path}")
            return True
        
        # 使用 ffmpeg 提取音频
        cmd = [
            'ffmpeg',
            '-i', video_path,
            '-vn',  # 不包含视频
            '-acodec', 'pcm_s16le',  # PCM 编码
            '-ar', '16000',  # 采样率
            '-ac', '1',  # 单声道
            '-y',  # 覆盖已存在的文件
            audio_output_path
        ]
        
        # 执行命令，隐藏输出
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=60  # 60秒超时
        )
        
        if result.returncode == 0:
            return True
        else:
            error_msg = result.stderr.decode('utf-8', errors='ignore')
            print(f"ffmpeg 错误: {error_msg[:200]}")
            return False
            
    except subprocess.TimeoutExpired:
        print(f"超时: 音频提取超过60秒 - {video_path}")
        return False
    except Exception as e:
        print(f"提取音频时出错: {str(e)}")
        return False


def convert_format(input_jsonl, output_jsonl, audio_output_dir, limit=None):
    """
    转换数据格式
    
    Args:
        input_jsonl: 输入的 JSONL 文件路径（caption 格式）
        output_jsonl: 输出的 JSONL 文件路径（query-solution 格式）
        audio_output_dir: 音频文件输出目录
        limit: 只处理前 n 条数据（None 表示处理全部）
    """
    # 创建音频输出目录
    os.makedirs(audio_output_dir, exist_ok=True)
    
    success_count = 0
    fail_count = 0
    skip_count = 0
    chinese_count = 0
    english_count = 0
    
    # 统计总行数用于进度条
    with open(input_jsonl, 'r', encoding='utf-8') as f:
        total_lines = sum(1 for _ in f)
    
    # 如果设置了 limit，使用较小的值
    if limit is not None:
        total_lines = min(total_lines, limit)
    
    with open(input_jsonl, 'r', encoding='utf-8') as fin, \
         open(output_jsonl, 'w', encoding='utf-8') as fout:
        
        for idx, line in enumerate(tqdm(fin, total=total_lines, desc="转换进度")):
            # 如果设置了 limit 并且已达到限制，退出循环
            if limit is not None and idx >= limit:
                break
            try:
                # 解析输入数据
                data = json.loads(line.strip())
                
                # 提取必要字段
                video_path = data.get('video_path', '')
                video_filename = data.get('video_filename', '')
                
                # 提取 caption（可能在不同位置）
                caption_result = data.get('caption_result', {})
                if isinstance(caption_result, dict):
                    caption = caption_result.get('caption', '')
                else:
                    caption = ''
                
                # 提取 metadata
                metadata_str = data.get('metadata', '')
                metadata = extract_metadata_from_bangumi(metadata_str)
                
                # 检查必要字段
                if not video_path:
                    print(f"跳过: 缺少 video_path")
                    skip_count += 1
                    continue
                
                if not caption:
                    print(f"跳过: 缺少 caption - {video_path}")
                    skip_count += 1
                    continue
                
                # 检测语言
                language = detect_language(caption)
                
                # 生成音频文件名和路径
                audio_filename = generate_audio_filename(video_path)
                audio_path = os.path.join(audio_output_dir, audio_filename)
                
                # 提取音频
                audio_extracted = extract_audio_with_ffmpeg(video_path, audio_path)
                
                if not audio_extracted:
                    print(f"警告: 音频提取失败，但继续处理 - {video_path}")
                
                # 根据语言构建 query 字符串
                if language == 'chinese':
                    if metadata:
                        query_text = f"<video><audio>\n请用中文描述这个视频。\n\nMetadata: {metadata}"
                    else:
                        query_text = "<video><audio>\n请用中文描述这个视频。"
                    chinese_count += 1
                else:  # english
                    if metadata:
                        query_text = f"<video><audio>\nDescribe this video in English.\n\nMetadata: {metadata}"
                    else:
                        query_text = "<video><audio>\nDescribe this video in English."
                    english_count += 1
                
                # 构建新格式的数据
                new_data = {
                    "query": query_text,
                    "solution": caption,
                    "videos": [video_path],
                    "audios": [audio_path] if audio_extracted else []
                }
                
                # 添加 metadata 字段（如果存在）
                if metadata:
                    new_data["metadata"] = metadata
                
                # 写入输出文件
                fout.write(json.dumps(new_data, ensure_ascii=False) + '\n')
                success_count += 1
                
            except json.JSONDecodeError as e:
                print(f"JSON 解析错误 (行 {idx + 1}): {str(e)}")
                fail_count += 1
            except Exception as e:
                print(f"处理错误 (行 {idx + 1}): {str(e)}")
                fail_count += 1
    
    print(f"\n转换完成!")
    print(f"成功: {success_count} 条")
    print(f"  - 中文: {chinese_count} 条")
    print(f"  - 英文: {english_count} 条")
    print(f"跳过: {skip_count} 条")
    print(f"失败: {fail_count} 条")
    print(f"输出文件: {output_jsonl}")
    print(f"音频目录: {audio_output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description='将 caption 格式转换为 query-solution 格式，并提取音频'
    )
    parser.add_argument(
        '-i', '--input',
        required=True,
        help='输入的 JSONL 文件路径'
    )
    parser.add_argument(
        '-o', '--output',
        required=True,
        help='输出的 JSONL 文件路径'
    )
    parser.add_argument(
        '-a', '--audio-dir',
        required=True,
        help='音频文件输出目录'
    )
    parser.add_argument(
        '-n', '--limit',
        type=int,
        default=None,
        help='只处理前 n 条数据（默认处理全部）'
    )
    
    args = parser.parse_args()
    
    # 检查输入文件是否存在
    if not os.path.exists(args.input):
        print(f"错误: 输入文件不存在: {args.input}")
        return
    
    # 执行转换
    convert_format(args.input, args.output, args.audio_dir, limit=args.limit)


if __name__ == '__main__':
    main()
