#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ASR API 包装脚本
支持从视频文件提取音频后调用新 ASR API 进行转录和说话人分离
API Endpoint: https://h98ededh9abjcghkjdgoj5e95m8b9qdm.openapi-qb-ai.sii.edu.cn/generate
"""

import os
import json
import sys
import time
import base64
import asyncio
import tempfile
import argparse
import aiohttp
import aiofiles
from tqdm.asyncio import tqdm as atqdm
from pathlib import Path

# -------------------------
# 配置
# -------------------------
# 新 ASR API 配置
def _load_api_keys():
    """从环境变量 INF_API_KEYS（逗号分隔）或 INF_API_KEY 加载 API 密钥列表"""
    keys_str = os.getenv("INF_API_KEYS", "").strip()
    if keys_str:
        return [k.strip() for k in keys_str.split(",") if k.strip()]
    single = os.getenv("INF_API_KEY", "").strip()
    if single:
        return [single]
    # 默认 key
    return [
        "pFSDwAaItDUG+vosyfgGybB066eZPHPmztCLVe9EN4U=",
    ]

MTD_API_KEYS = _load_api_keys()
MTD_API_BASE_URL = os.getenv("MTD_API_BASE_URL", "https://h98ededh9abjcghkjdgoj5e95m8b9qdm.openapi-qb-ai.sii.edu.cn")
MTD_API_ENDPOINT = "/generate"

# 默认配置
DEFAULT_MAX_WORKERS = int(os.getenv("MAX_WORKERS", "30"))
DEFAULT_REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "600"))
DEFAULT_MAX_RETRIES = 5
DEFAULT_RETRY_DELAY = 5

# 音频提取配置
EXTRACT_AUDIO = True
AUDIO_FORMAT = "wav"
FFMPEG_PATH = os.getenv("FFMPEG_PATH", "ffmpeg")

# ASR 提示词
ASR_PROMPT = "请将音频转写为文本，每一段需以起始时间戳和说话人编号（[S01]、[S02]、[S03]…）开头，正文为对应的语音内容，并在段末标注结束时间戳，以清晰标明该段语音范围。"

# 采样参数
SAMPLING_PARAMS = {
    "max_new_tokens": 512,
    "temperature": 0.0,
    "top_k": 20,
    "top_p": 1.0,
    "repetition_penalty": 1.0
}

# -------------------------
# 工具函数
# -------------------------

def _dump_json_line(obj: dict) -> str:
    """序列化为 JSON 行，ensure_ascii=False 保证中文等 Unicode 正确输出。"""
    return json.dumps(obj, ensure_ascii=False) + "\n"

async def extract_audio_from_video(video_path: str, output_audio_path: str = None) -> str:
    """从视频文件提取音频（异步版本）"""
    if output_audio_path is None:
        temp_dir = tempfile.gettempdir()
        video_name = Path(video_path).stem
        output_audio_path = os.path.join(temp_dir, f"{video_name}_audio.{AUDIO_FORMAT}")
    
    cmd = [
        FFMPEG_PATH,
        "-i", video_path,
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        "-y",
        output_audio_path
    ]
    
    try:
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE
        )
        
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=60)
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()
            raise TimeoutError("音频提取超时")
        
        if process.returncode != 0:
            # 安全解码 stderr，避免非 UTF-8 输出导致崩溃
            stderr_msg = stderr.decode("utf-8", errors="replace") if stderr else ""
            raise RuntimeError(f"ffmpeg 提取音频失败: {stderr_msg}")
        
        if not os.path.exists(output_audio_path):
            raise FileNotFoundError(f"音频文件未生成: {output_audio_path}")
        
        file_size = os.path.getsize(output_audio_path)
        if file_size > 10 * 1024 * 1024:  # 10MB
            raise ValueError(f"音频文件过大 ({file_size / 1024 / 1024:.2f}MB)，超过10MB限制")
        
        return output_audio_path
        
    except FileNotFoundError:
        raise RuntimeError(f"ffmpeg 未找到，请安装 ffmpeg 或设置 FFMPEG_PATH 环境变量")

async def call_mtd_api(audio_path: str, session: aiohttp.ClientSession, api_key: str = None) -> dict:
    """调用新 ASR API 进行音频转录和说话人分离（异步版本）。api_key 为空时使用 MTD_API_KEYS[0]。"""
    key = (api_key or (MTD_API_KEYS[0] if MTD_API_KEYS else ""))
    
    # 读取音频文件并进行 base64 编码
    async with aiofiles.open(audio_path, "rb") as f:
        audio_bytes = await f.read()
    
    audio_base64 = base64.b64encode(audio_bytes).decode('utf-8')
    
    # 确定 MIME 类型
    audio_ext = Path(audio_path).suffix.lower()
    mime_type_map = {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".m4a": "audio/mp4",
        ".flac": "audio/flac",
    }
    mime_type = mime_type_map.get(audio_ext, "audio/wav")
    
    # 构建新的 API payload
    payload = {
        "text": ASR_PROMPT,
        "audio_data": f"data:{mime_type};base64,{audio_base64}",
        "sampling_params": SAMPLING_PARAMS
    }
    
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {key}",
    }
    
    timeout = aiohttp.ClientTimeout(total=DEFAULT_REQUEST_TIMEOUT)
    
    async with session.post(
        f"{MTD_API_BASE_URL}{MTD_API_ENDPOINT}",
        headers=headers,
        json=payload,
        timeout=timeout
    ) as response:
        response.raise_for_status()
        # 显式使用 UTF-8 解码，确保 API 返回的中文 text 正确解析
        body = await response.text(encoding="utf-8")
        return json.loads(body)

def format_transcription_result(api_result: dict) -> dict:
    """格式化 API 响应结果，确保提取的文本为中文等 Unicode 字符串。"""
    full_text = ""
    
    # 新 API 返回顶层 "text" 字段（中文转写结果）
    if "text" in api_result:
        raw = api_result.get("text", "")
        # 确保是 str；若误为 list 则拼接
        full_text = raw if isinstance(raw, str) else " ".join(str(x) for x in raw)
    elif "asr_transcription_result" in api_result:
        asr_result = api_result.get("asr_transcription_result", {})
        full_text = asr_result.get("full_text", "")
        segments = asr_result.get("segments", [])
        if not full_text and segments:
            full_text = " ".join([seg.get("text", "") for seg in segments])
    elif "transcription" in api_result:
        full_text = api_result.get("transcription", "")
    
    # 返回格式化结果（full_text 为 Unicode 字符串，写入 JSON 时需 ensure_ascii=False）
    return {
        "full_text": full_text,
        "raw_response": api_result
    }

# -------------------------
# 核心处理函数
# -------------------------

def _get_video_path_from_item(item):
    """从单条记录中获取视频路径（支持 videos 或 video_path 字段）"""
    videos = item.get("videos", item.get("video_path"))
    if isinstance(videos, list) and videos:
        return videos[0]
    if isinstance(videos, str) and videos.strip():
        return videos.strip()
    return ""


async def process_item_with_retry(item, session, max_retries, retry_delay, request_timeout, attempt=1, api_key=None):
    """处理单个数据项，带重试机制（异步版本）。api_key 用于多 key 轮询。"""
    videos = item.get("videos", item.get("video_path", []))
    if isinstance(videos, str):
        videos = [videos] if videos.strip() else []
    meta_info = item.get("meta_data", "")
    asr = item.get("asr", "")

    actual_video_path = _get_video_path_from_item(item)
    
    audio_path = None
    temp_audio = False
    
    try:
        if not os.path.exists(actual_video_path):
            raise FileNotFoundError(f"视频文件不存在: {actual_video_path}")

        file_size = os.path.getsize(actual_video_path)
        file_size_mb = file_size / (1024 * 1024)
        
        print(f"[{time.strftime('%H:%M:%S')}] 开始处理: {os.path.basename(actual_video_path)} (大小: {file_size_mb:.2f}MB, 尝试 {attempt}/{max_retries})")
        
        if EXTRACT_AUDIO:
            start_extract = time.time()
            print(f"[{time.strftime('%H:%M:%S')}] 开始提取音频...")
            
            temp_dir = tempfile.gettempdir()
            video_name = Path(actual_video_path).stem
            audio_path = os.path.join(temp_dir, f"{video_name}_{int(time.time() * 1000)}.{AUDIO_FORMAT}")
            temp_audio = True
            
            audio_path = await extract_audio_from_video(actual_video_path, audio_path)
            
            extract_time = time.time() - start_extract
            audio_size_mb = os.path.getsize(audio_path) / (1024 * 1024)
            print(f"[{time.strftime('%H:%M:%S')}] 音频提取完成 (耗时: {extract_time:.2f}秒, 大小: {audio_size_mb:.2f}MB)")
        else:
            audio_path = actual_video_path

        print(f"[{time.strftime('%H:%M:%S')}] 开始调用 ASR API...")
        start_api = time.time()
        
        try:
            api_result = await call_mtd_api(audio_path, session, api_key=api_key)
            
            api_time = time.time() - start_api
            print(f"[{time.strftime('%H:%M:%S')}] API调用成功 (耗时: {api_time:.2f}秒)")
            
            transcription_result = format_transcription_result(api_result)
            
            # 在原始条目的所有字段基础上仅添加/更新 asr 和 mtd_transcription，不删除、不覆盖其它字段
            result = dict(item)
            result["asr"] = transcription_result["full_text"]
            result["mtd_transcription"] = transcription_result
            
        except asyncio.TimeoutError:
            api_time = time.time() - start_api
            print(f"[{time.strftime('%H:%M:%S')}] API调用超时 (耗时: {api_time:.2f}秒)")
            raise TimeoutError(f"请求超时 (超过{request_timeout}秒)")
            
        except aiohttp.ClientResponseError as e:
            api_time = time.time() - start_api
            error_detail = ""
            try:
                error_detail = await e.response.json() if hasattr(e, 'response') else str(e)
            except:
                error_detail = str(e)
            
            print(f"[{time.strftime('%H:%M:%S')}] API调用失败 (耗时: {api_time:.2f}秒): {error_detail}")
            
            if isinstance(error_detail, dict):
                error_code = error_detail.get("code", 0)
                if error_code in [4290, 5001, 5003, 5004]:
                    if attempt < max_retries:
                        print(f"[{time.strftime('%H:%M:%S')}] 准备重试 ({attempt + 1}/{max_retries})...")
                        await asyncio.sleep(retry_delay * attempt)
                        return await process_item_with_retry(item, session, max_retries, retry_delay, request_timeout, attempt + 1, api_key)
            
            raise
            
        except aiohttp.ClientError as api_error:
            api_time = time.time() - start_api
            print(f"[{time.strftime('%H:%M:%S')}] API调用失败 (耗时: {api_time:.2f}秒): {api_error}")
            
            if attempt < max_retries:
                error_str = str(api_error).lower()
                if any(k in error_str for k in ["timeout", "network", "connection", "502", "503", "504"]):
                    print(f"[{time.strftime('%H:%M:%S')}] 准备重试 ({attempt + 1}/{max_retries})...")
                    await asyncio.sleep(retry_delay * attempt)
                    return await process_item_with_retry(item, session, max_retries, retry_delay, request_timeout, attempt + 1, api_key)
            raise

    except TimeoutError as e:
        print(f"[{time.strftime('%H:%M:%S')}] ⚠️ 处理超时: {actual_video_path}")
        if attempt < max_retries:
            print(f"[{time.strftime('%H:%M:%S')}] 准备重试 ({attempt + 1}/{max_retries})...")
            await asyncio.sleep(retry_delay * attempt)
            return await process_item_with_retry(item, session, max_retries, retry_delay, request_timeout, attempt + 1, api_key)
        # 保留原始所有字段，仅添加/更新 asr 和 mtd_transcription
        result = dict(item)
        result["asr"] = ""
        result["mtd_transcription"] = {"error": f"超时 (超过{request_timeout}秒)"}
        
    except Exception as e:
        error_msg = str(e)
        print(f"[{time.strftime('%H:%M:%S')}] ❌ 处理错误: {actual_video_path}")
        print(f"    错误信息: {error_msg}")
        
        if attempt < max_retries:
            error_str = error_msg.lower()
            if any(k in error_str for k in ["timeout", "network", "connection", "502", "503", "504", "429"]):
                print(f"[{time.strftime('%H:%M:%S')}] 准备重试 ({attempt + 1}/{max_retries})...")
                await asyncio.sleep(retry_delay * attempt)
                return await process_item_with_retry(item, session, max_retries, retry_delay, request_timeout, attempt + 1, api_key)
        
        # 保留原始所有字段，仅添加/更新 asr 和 mtd_transcription
        result = dict(item)
        result["asr"] = ""
        result["mtd_transcription"] = {"error": error_msg}
    
    finally:
        if temp_audio and audio_path and os.path.exists(audio_path):
            try:
                os.remove(audio_path)
            except:
                pass
    
    return result

async def main():
    parser = argparse.ArgumentParser(description="ASR API 异步并发音频转录脚本（多 key 轮询，默认 30 并发）")
    parser.add_argument("--input", required=True, help="输入JSONL文件路径")
    parser.add_argument("--output", required=True, help="输出JSONL文件路径")
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS, help=f"最大并发数 (默认: {DEFAULT_MAX_WORKERS})")
    parser.add_argument("--timeout", type=int, default=DEFAULT_REQUEST_TIMEOUT, help=f"请求超时秒数 (默认: {DEFAULT_REQUEST_TIMEOUT})")
    parser.add_argument("--api-keys", type=str, default="", help="ASR API Keys，逗号分隔，多 key 轮询。也可用环境变量 INF_API_KEYS 或 INF_API_KEY")
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES, help=f"最大重试次数 (默认: {DEFAULT_MAX_RETRIES})")
    
    args = parser.parse_args()
    
    if args.api_keys:
        MTD_API_KEYS[:] = [k.strip() for k in args.api_keys.split(",") if k.strip()]
    
    if not MTD_API_KEYS:
        print("❌ 错误: 请设置有效的 INF_API_KEYS（逗号分隔）或 INF_API_KEY 环境变量")
        sys.exit(1)
    print(f"✅ 已加载 {len(MTD_API_KEYS)} 个 API Key，最大并发 {args.max_workers}")
    
    if EXTRACT_AUDIO:
        try:
            process = await asyncio.create_subprocess_exec(
                FFMPEG_PATH, "-version",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            await asyncio.wait_for(process.communicate(), timeout=5)
        except (FileNotFoundError, asyncio.TimeoutError):
            print(f"❌ 错误: 未找到 ffmpeg，请安装或设置 FFMPEG_PATH 环境变量")
            sys.exit(1)
    
    # 加载输入
    data_list = []
    if not os.path.exists(args.input):
        print(f"❌ 错误：输入文件 {args.input} 不存在。")
        sys.exit(1)

    print(f"📂 加载输入文件...")
    async with aiofiles.open(args.input, "r", encoding="utf-8", errors="replace") as f:
        async for line in f:
            line = line.strip()
            if line:
                try:
                    data_list.append(json.loads(line))
                except json.JSONDecodeError as e:
                    print(f"⚠️ JSON解析失败: {e}")
                    continue

    finished_paths = set()
    if os.path.exists(args.output):
        print(f"📂 检查已完成记录...")
        async with aiofiles.open(args.output, "r", encoding="utf-8", errors="replace") as f:
            async for line in f:
                line = line.strip()
                if line:
                    try:
                        obj = json.loads(line)
                        path = _get_video_path_from_item(obj)
                        if path:
                            finished_paths.add(path)
                    except (json.JSONDecodeError, KeyError):
                        continue
    
    print(f"✅ 总共加载了 {len(data_list)} 条记录。")
    print(f"✅ 检测到 {len(finished_paths)} 条已完成记录。")

    tasks_to_do = []
    for item in data_list:
        video_path = _get_video_path_from_item(item)
        if video_path and video_path not in finished_paths:
            tasks_to_do.append(item)
    
    if not tasks_to_do:
        print("✅ 所有任务都已完成，无需处理。")
        return

    print(f"📋 本次需要处理 {len(tasks_to_do)} 条记录。")
    
    # 异步并发处理
    start_time = time.time()
    
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    # 创建信号量控制并发数
    semaphore = asyncio.Semaphore(args.max_workers)
    completed_count = 0
    error_count = 0
    
    # 创建共享的 aiohttp session
    timeout_config = aiohttp.ClientTimeout(total=args.timeout + 300)
    connector = aiohttp.TCPConnector(limit=args.max_workers, limit_per_host=10)
    
    async def process_with_semaphore(item, idx, output_file, session):
        nonlocal completed_count, error_count
        async with semaphore:
            api_key = MTD_API_KEYS[idx % len(MTD_API_KEYS)]
            try:
                result = await process_item_with_retry(
                    item,
                    session,
                    args.max_retries,
                    DEFAULT_RETRY_DELAY,
                    args.timeout,
                    1,  # attempt
                    api_key,
                )
                
                # 写入结果（使用 ensure_ascii=False 保证中文正确写入）
                async with aiofiles.open(output_file, "a", encoding="utf-8", errors="replace") as f:
                    await f.write(_dump_json_line(result))
                
                completed_count += 1
                
                if result.get("mtd_transcription", {}).get("error"):
                    error_count += 1
                
                return result
                
            except asyncio.TimeoutError:
                video_path = _get_video_path_from_item(item)
                video_name = os.path.basename(str(video_path)) if video_path else "未知路径"
                print(f"\n❌ 任务超时: {video_name}")
                error_count += 1
                
                # 保留原始所有字段，仅添加/更新 asr 和 mtd_transcription
                error_result = dict(item)
                error_result["asr"] = ""
                error_result["mtd_transcription"] = {"error": "任务超时"}
                
                async with aiofiles.open(output_file, "a", encoding="utf-8", errors="replace") as f:
                    await f.write(_dump_json_line(error_result))
                
                return error_result
                
            except Exception as e:
                video_path = _get_video_path_from_item(item)
                video_name = os.path.basename(str(video_path)) if video_path else "未知路径"
                print(f"\n❌ 处理 {video_name} 时发生异常: {e}")
                import traceback
                traceback.print_exc()
                error_count += 1
                
                # 保留原始所有字段，仅添加/更新 asr 和 mtd_transcription
                error_result = dict(item)
                error_result["asr"] = ""
                error_result["mtd_transcription"] = {"error": str(e)}
                
                async with aiofiles.open(output_file, "a", encoding="utf-8", errors="replace") as f:
                    await f.write(_dump_json_line(error_result))
                
                return error_result
    
    # 使用共享的 session 处理所有任务
    async with aiohttp.ClientSession(timeout=timeout_config, connector=connector) as session:
        # 创建所有任务
        tasks = [
            process_with_semaphore(item, idx, args.output, session)
            for idx, item in enumerate(tasks_to_do)
        ]
        
        # 使用 tqdm 显示进度
        print("🚀 开始异步并发处理...")
        for coro in atqdm.as_completed(tasks, total=len(tasks), desc="处理进度", unit="条"):
            await coro

    elapsed_time = time.time() - start_time
    print()
    print("=" * 60)
    print("✅ 全部任务处理完毕！")
    print(f"   总耗时: {elapsed_time:.2f}秒 ({elapsed_time/60:.2f}分钟)")
    print(f"   成功: {completed_count - error_count} 条")
    print(f"   失败: {error_count} 条")
    print(f"   最终输出文件：{args.output}")
    print("=" * 60)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n⚠️ 用户中断")
        sys.exit(130)
    except Exception as e:
        print(f"\n❌ 致命错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
