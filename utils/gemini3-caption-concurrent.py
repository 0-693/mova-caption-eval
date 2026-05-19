#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FuturesTimeoutError

from google import genai
from google.genai import types
from tqdm import tqdm

# -------------------------
# Gemini 配置
# -------------------------
# 设置 API KEY (请确保这是一个有效的 key)
os.environ['GEMINI_API_KEY'] = "AIzaSyCKrKfOxJjErGrgr2X0K4QoL921Jhm8cwk"

# 初始化客户端
client = genai.Client()

# -------------------------
# 文件路径与并发配置（可通过环境变量覆盖）
# -------------------------
input_jsonl = os.getenv("INPUT_JSONL", "/inspire/ssd/project/video-generation/public/luoyinze/eval-pipeline-multitalk/eval-data/video_mt-gt.jsonl")
output_jsonl = os.getenv("OUTPUT_JSONL", "/inspire/ssd/project/video-generation/public/luoyinze/eval-pipeline-multitalk/eval-data/video_mt-gt3.jsonl")
MAX_WORKERS = int(os.getenv("GEMINI_MAX_WORKERS", "8"))
# 单条推理超时（秒），超时则跳过该条并写入失败记录，默认 5 分钟
ITEM_TIMEOUT = int(os.getenv("GEMINI_ITEM_TIMEOUT", "300"))
# 轮询间隔（秒），每这么久检查一次是否有新完成，避免一次阻塞过久
POLL_INTERVAL = int(os.getenv("GEMINI_POLL_INTERVAL", "60"))

# -------------------------
# Gemini system prompt
# -------------------------
BASE_PROMPT = """
# 任务描述
你是一个音视频描述专家，在我提供一段音视频及其对应的元信息后，你的任务是为提供的音视频片段生成一段全面、详细、客观且连贯的自然语言描述。这份描述必须同时捕捉到视觉、听觉和时序三个维度的关键信息。生成的描述应足够丰富，以便AI模型在训练时能够学习到视觉元素、动作、声音和语音之间的关联。

# 描述的核心要素
- 描述应该有一种指令的风格，这个生成的描述可以直接用来输入给视频生成模型进行视频生成；
- 若视频中所见场景、角色、画面构图明显与某知名影视剧、动画片、游戏等 IP 对应、某电影场景、某游戏画面），你可以在整体风格段落简要注明。如果不能确认，则可忽略此项。
- 描述应该包含详细的视觉和听觉信息，详细到盲人都能理解的程度；
- 输出的音视频描述应该系统性地涵盖整体风格和分镜头细粒度描述两个部分，都使用连贯的自然语言描述；

## 整体风格
- 应该首先描述视频的整体风格，这种风格的描述应该类似于常见视频网站（例如YouTube,TikTok,哔哩哔哩,抖音等）上对于视频的分类。这个风格描述应该是这段视频最具代表性和辨识度的风格，而不是一些不重要、笼统的风格。使用一个独立的段落来描述整体风格，但需要保持精炼，不能太长。不要使用太过于复杂的形容词；
- 贯穿整个视频片段的要素应该在整体风格描述中体现，例如字幕，水印，logo等等

## 镜头细粒度描述
在描述完整体风格之后，你需要对视频的细节进行细粒度描述。一段视频通常包含一个或多个镜头，你需要以镜头的粒度来描述视频的细节。每个镜头的描述使用一个独立的段落，描述需要满足以下几个方面的要求：
- 包含详细，完整，准确的视觉信息，包括画面中一切会被观众注意到的所有细节，但不要过度推理或细究；
- 如果有大量的文本内容，请完整地提取所有文本内容并以自然地方式包含在描述中；
- 包含详细，完整，准确的听觉信息，包括环境声音、背景音乐、语音等，如果有语音，需要准确地描述说话人、语音风格，语音前后的主体动作等。语音转录文本必须使用语音对应的语言或方言（不需要进行翻译），可以跟别的描述部分使用不同的语言。没有的信息不需要描述；
- 整个镜头全部信息的描述要保持时序性，视觉信息、主体动作、听觉信息等应该使用具有时序性的自然语言来进行描述；
- 镜头不需要给出具体的持续时间，直接自然分段即可；

## 最终输出格式
第一段是视频整体风格的自然语言描述，紧接着是分段的镜头细粒度描述，描述不要用括号或者冒号对概念进行解释，需要连贯的自然语言描述。

# 描述要求
- 详细、准确地描述视频的所有细节信息，包括视觉与听觉与时序信息
- 描述的主体请使用简体中文；
- 输出必须是纯自然语言段落，不允许出现任何标题或 Markdown 符号，尤其是"###"，比如"### 整体风格"、"### 镜头细粒度描述"等；
"""

# -------------------------
# 核心处理函数
# -------------------------

def _get_video_path_from_item(item):
    """从 item 中取视频路径（支持 video_path 或 videos 列表）。"""
    vp = item.get("video_path") or item.get("videos")
    if isinstance(vp, list) and vp and isinstance(vp[0], str):
        return vp[0].strip()
    if isinstance(vp, str) and vp.strip():
        return vp.strip()
    return ""


def process_item(item):
    """处理单个数据项，包括调用 Gemini API 和构建输出。"""
    actual_video_path = _get_video_path_from_item(item)
    meta_info = item.get("meta_data", "")
    asr = item.get("asr", "")

    try:
        # 读取视频（路径为空或文件不存在时仍会写出输出行，便于后续转换/评测）
        if not actual_video_path:
            raise FileNotFoundError("视频路径为空（请检查数据中是否有 video_path 或 videos 字段）")
        if not os.path.exists(actual_video_path):
            raise FileNotFoundError(f"视频文件不存在: {actual_video_path}")

        with open(actual_video_path, "rb") as f:
            video_bytes = f.read()

        config = types.GenerateContentConfig(
            media_resolution=types.MediaResolution.MEDIA_RESOLUTION_HIGH
        )
        
        video_part = types.Part(
            inline_data=types.Blob(
                data=video_bytes,
                mime_type="video/mp4"
            ),
            video_metadata=types.VideoMetadata(fps=2)  # 设置 FPS=2
        )

        # 调用 Gemini 模型
        resp = client.models.generate_content(
            model="gemini-3-pro-preview",
            contents=[
                video_part,
                BASE_PROMPT,
                f"\n# 元信息：\n{meta_info}"
            ],
            config=config
        )

        caption_3p = resp.text.strip()

    except Exception as e:
        caption_3p = f"生成失败: {str(e)}"
        print(f"\n错误：处理视频 {actual_video_path!r} 时发生异常：{e}")

    # 构建输出对象（统一写出字符串 video_path，便于转换和评测匹配）
    return {
        "video_path": actual_video_path,
        "videos": item.get("videos", [actual_video_path] if actual_video_path else []),
        "meta_data": meta_info,
        "asr": asr,
        "gemini3pro_caption": caption_3p,
    }

# -------------------------
# 主流程
# -------------------------

def main():
    """主执行函数"""
    global input_jsonl, output_jsonl
    if os.getenv("INPUT_JSONL"):
        input_jsonl = os.getenv("INPUT_JSONL")
    if os.getenv("OUTPUT_JSONL"):
        output_jsonl = os.getenv("OUTPUT_JSONL")
    out_dir = os.path.dirname(output_jsonl)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    # 1. 加载输入并处理断点
    data_list = []
    if not os.path.exists(input_jsonl):
        print(f"错误：输入文件 {input_jsonl} 不存在。")
        sys.exit(1)

    with open(input_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data_list.append(json.loads(line))

    finished_paths = set()
    if os.path.exists(output_jsonl):
        with open(output_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        obj = json.loads(line)
                        # video_path 可能是列表，需要转换为字符串或取第一个元素
                        video_path = obj["video_path"]
                        if isinstance(video_path, list) and video_path:
                            finished_paths.add(video_path[0])  # 使用第一个视频路径作为标识
                        elif isinstance(video_path, str):
                            finished_paths.add(video_path)
                    except (json.JSONDecodeError, KeyError):
                        continue
    
    print(f"总共加载了 {len(data_list)} 条记录。")
    print(f"检测到 {len(finished_paths)} 条已完成记录。")

    # 过滤掉已完成的任务（与 _get_video_path_from_item 一致：支持 video_path 或 videos）
    tasks_to_do = []
    for item in data_list:
        path = _get_video_path_from_item(item)
        if not path:
            continue
        if path not in finished_paths:
            tasks_to_do.append(item)
    
    if not tasks_to_do:
        print("所有任务都已完成，无需处理。")
        return

    print(f"本次需要处理 {len(tasks_to_do)} 条记录。（单条超时: {ITEM_TIMEOUT}s，每 {POLL_INTERVAL}s 检查一次，超时则跳过）")

    def write_fail_row(fp, item, reason):
        path = _get_video_path_from_item(item) if item else ""
        row = {
            "video_path": path or "",
            "videos": (item.get("videos") or [path]) if item else [],
            "gemini3pro_caption": reason,
        }
        fp.write(json.dumps(row, ensure_ascii=False) + "\n")
        fp.flush()

    # 2. 并发处理：短轮询 + 累计超时，避免一直卡在「等最后一个」
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor, \
         open(output_jsonl, "a", encoding="utf-8") as output_fp:
        
        future_to_item = {executor.submit(process_item, item): item for item in tasks_to_do}
        progress_bar = tqdm(total=len(tasks_to_do), desc="处理进度")
        remaining = dict(future_to_item)
        first_wait_time = None  # 从第一次「等不到新完成」开始计时

        while remaining:
            try:
                for future in as_completed(list(remaining.keys()), timeout=POLL_INTERVAL):
                    item = remaining.pop(future)
                    first_wait_time = None
                    try:
                        result = future.result(timeout=1)
                        output_fp.write(json.dumps(result, ensure_ascii=False) + "\n")
                        output_fp.flush()
                    except Exception as e:
                        path = _get_video_path_from_item(item) or ""
                        print(f"\n处理 {path or '未知'} 时异常: {e}")
                        write_fail_row(output_fp, item, f"生成失败: {str(e)[:200]}")
                    progress_bar.update(1)
            except (FuturesTimeoutError, TimeoutError):
                pending = [(f, remaining[f]) for f in list(remaining) if not f.done()]
                if not pending:
                    break
                if first_wait_time is None:
                    first_wait_time = time.time()
                elapsed = time.time() - first_wait_time
                if elapsed >= ITEM_TIMEOUT:
                    print(f"\n⚠️ 已等待 {int(elapsed)}s，将 {len(pending)} 条未完成标记为超时跳过")
                    for f, item in pending:
                        write_fail_row(output_fp, item, f"超时跳过(>{ITEM_TIMEOUT}s)")
                        progress_bar.update(1)
                        remaining.pop(f, None)
                    output_fp.flush()
                    print("已写入结果并退出（不等待卡住的任务线程）。")
                    os._exit(0)
                print(f"\n仍等待 {len(pending)} 条... ({int(ITEM_TIMEOUT - elapsed)}s 后跳过)")

    print("\n\n全部任务处理完毕！")
    print(f"最终输出文件：{output_jsonl}")

if __name__ == "__main__":
    main()
