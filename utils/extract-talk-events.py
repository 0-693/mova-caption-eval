#!/usr/bin/env python3
"""
从events中提取包含说话内容的事件

使用方法:
python core/extract-talk-events.py <输入JSONL文件> [输出JSONL文件]

示例:
python core/extract-talk-events.py eval-data/data.jsonl
python core/extract-talk-events.py eval-data/data.jsonl eval-data/data_with_talk_events.jsonl
"""

import os
import sys
import re
import ast
import json
import asyncio
import traceback
import time
import random
import hashlib
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import aiohttp

# ============================ 配置 ============================
INF_API_KEY = os.getenv("INF_API_KEY", "m9/aCBFAy4sHzMD27018GKgHqCunpP+UtZawVRGg1O4=")
INF_API_BASE = os.getenv("INF_API_BASE")
INF_MODEL = os.getenv("INF_MODEL", "default")
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "300"))
EVAL_TEMPERATURE = float(os.getenv("EVAL_TEMPERATURE", "0"))
EVAL_TOP_P = float(os.getenv("EVAL_TOP_P", "1"))
EVAL_TOP_K = int(os.getenv("EVAL_TOP_K", "1"))

BASE_URLS_WITH_WEIGHTS = [
    ("https://dckhjkhmh59ecakqkjjpjdge9mbadbbe.openapi-qb-ai.sii.edu.cn/v1", 2),
    ("https://mhmg5dh9m5kpcdpbmdgqjp9cc8p9cdp5.openapi-qb.sii.edu.cn/v1", 1),
    ("https://98qqgohodcpgcqbgmqbhbqmokacdjhce.openapi-qb.sii.edu.cn/v1", 2),
]

USE_DYNAMIC_URL = INF_API_BASE is None


def get_weighted_random_base_url() -> str:
    urls, weights = zip(*BASE_URLS_WITH_WEIGHTS)
    total_weight = sum(weights)
    if total_weight <= 0:
        raise ValueError(f"权重总和必须大于0，当前权重总和为: {total_weight}")
    normalized_weights = [w / total_weight for w in weights]
    return random.choices(urls, weights=normalized_weights, k=1)[0]


def get_chat_completions_url() -> str:
    api_base = get_weighted_random_base_url() if USE_DYNAMIC_URL else INF_API_BASE
    return f"{api_base.rstrip('/')}/chat/completions"
# =============================================================

# ---------------- 说话事件提取 Prompt ----------------
SYSTEM_PROMPT = """你是一个专业的视频事件分析专家。你的任务是从给定的事件列表中，识别并提取所有**包含说话/对话内容**的事件。

**识别标准（满足以下任一条即可）：**
1. **包含引号内的说话内容**（中文引号""或英文引号""）
2. **包含说话动作词汇**：如"说"、"说道"、"讲"、"叫"、"喊"、"唱"、"念"、"读"、"朗读"、"解说"、"旁白"、"配音"、"画外音"、"对话"、"交谈"、"回答"、"询问"、"自言自语"等
3. **包含台词相关描述**：如"台词"、"对白"、"独白"、"歌词"、"念白"等
4. **包含语音/声音描述（但需有语义内容）**：如"用...声音说"、"以...语调讲述"等

**重要排除项（即使包含说话词汇也不提取）：**
- **纯字幕描述**：只描述"屏幕显示..."、"字幕出现..."、"下方显示文字..."等，没有说话人或说话动作
- **纯动作描述**：只有"张嘴"、"开口"等动作，没有明确的说话内容或说话动词
- **纯音乐/音效描述**：如"背景音乐"、"钢琴声"、"鼓声"等（除非明确是人声演唱）

**提取示例：**

✅ **应该提取**（包含说话/对话）：
- "男子说道："你好，欢迎来到这里。""（有引号+说话动词）
- "解说员解说道："这是一场激烈的比赛。""（有解说动词+引号）
- "主唱唱出歌词："hold me now, touch me now"。"（有唱+歌词）
- "女性画外音以清晰且充满热情的英语开始介绍，朗读"sweeping staircases"。"（画外音+朗读）
- "角色用疑惑且沉思的男声自言自语道："这曲子 怎么越听越耳熟啊""（自言自语+引号）
- "角色在震惊中大声喊道："我靠 这个不是 星空吗""（喊道+引号）
- "主唱深情演唱台词"I love you""（演唱+台词）
- "女子用温柔的声音说了一段话"（说话动词，即使无引号）
- "男子念出了一段独白"（念+独白）
- "旁白讲述故事情节"（旁白+讲述）
- "配音演员配音道..."（配音动词）

❌ **不应该提取**（不包含说话内容）：
- "主唱对着立式麦克风深情演唱。"（只有演唱动作，无具体内容）
- "奥恰洛夫兴奋地挥动拳头并大声怒吼庆祝。"（怒吼无语义内容）
- "奥恰洛夫的庆祝喊声清晰可闻。"（喊声无具体内容）
- "屏幕正中央出现两行白色的无衬线字体文本。"（纯字幕显示，无说话人）
- "屏幕下方出现黄色字幕："如果我有一个问题，我就找一本书。""（纯字幕，无说话动作）
- "马龙张开嘴巴准备说话。"（只有动作准备，未实际说话）
- "背景音乐是一段节奏缓慢、旋律优美且轻柔的钢琴独奏，琴声空灵。"（音乐，非人声）
- "镜头切换至马龙的侧面特写。"（纯镜头描述）
- "视频使用固定机位的延时拍摄手法。"（纯拍摄手法）

**判断要点：**
- **核心**：事件中是否有人在说话、唱歌、朗读、解说等产生有语义的语音内容
- **引号不是必须**：即使没有引号，只要有明确的说话动作词汇（如"说"、"讲"、"念"、"唱台词"等）就应提取
- **排除纯字幕**：如果只是描述屏幕上的文字，没有说话人，不提取
- **排除纯音效**：背景音乐、音效、无语义的喊声不算说话
- 必须**原样复制**事件文本，不要修改、改写或翻译
- 按照原始顺序排列

"""

USER_PROMPT_TEMPLATE = """请从以下事件列表中，识别并提取所有**包含说话/对话内容**的事件。

**提取要求（满足以下任一条即可）：**
1. 包含引号内的说话内容
2. 包含说话动作词汇（如"说"、"讲"、"叫"、"喊"、"唱"、"念"、"读"、"解说"、"旁白"、"配音"、"画外音"、"对话"、"自言自语"等）
3. 包含台词相关描述（如"台词"、"对白"、"独白"、"歌词"等）
4. 包含语音/声音描述且有语义内容

**特别注意排除：**
- 纯字幕显示（如"屏幕下方出现黄色字幕：..."，无说话人或说话动作）
- 纯动作描述（如"张嘴准备说话"，未实际说话）
- 纯音乐/音效（如"背景音乐"、"钢琴声"，非人声演唱）
- 无语义的喊声（如"怒吼庆祝"，无具体内容）

**核心判断**：事件中是否有人在说话、唱歌、朗读、解说等产生有语义的语音内容。

原样复制符合条件的事件，不要修改。直接输出JSON结果。

**输出格式（JSON）：**
```json
{{
  "talk_events": [
    "事件1原文",
    "事件2原文",
    ...
  ],
  "talk_events_count": 提取的事件总数（整数）
}}
```

**输入事件列表：**
{events_json}
"""


# ---------------- 工具函数 ----------------
def load_jsonl(path: str) -> List[dict]:
    """加载JSONL文件"""
    items = []
    if not os.path.exists(path):
        print(f"❌ 文件不存在: {path}")
        return items
    
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            try:
                items.append(json.loads(line))
            except Exception as e:
                print(f"⚠️ 第 {line_num} 行解析失败: {e}")
                continue
    
    print(f"✅ 加载 {len(items)} 条记录")
    return items


def save_jsonl(path: str, items: List[dict]) -> None:
    """保存JSONL文件"""
    try:
        with open(path, "w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"✅ 已保存 {len(items)} 条记录到: {path}")
    except Exception as e:
        print(f"❌ 保存失败: {e}")
        raise


# ---------------- 进度保存和恢复 ----------------
def get_progress_file_path(input_file: str, output_file: str) -> Path:
    """获取进度文件路径"""
    input_path = Path(input_file)
    output_path = Path(output_file)
    
    # 使用输入和输出文件的哈希值生成唯一的进度文件名
    file_hash = hashlib.md5(f"{input_path}{output_path}".encode()).hexdigest()[:8]
    progress_file = output_path.parent / f".{output_path.stem}_progress_{file_hash}.json"
    return progress_file


def load_progress(progress_file: Path) -> Dict[str, dict]:
    """加载进度文件，返回已处理的记录（key是video路径，value是结果）"""
    if not progress_file.exists():
        return {}
    
    try:
        with open(progress_file, "r", encoding="utf-8") as f:
            progress_data = json.load(f)
        
        # 验证进度文件格式
        if not isinstance(progress_data, dict):
            print(f"⚠️ 进度文件格式错误，将重新开始")
            return {}
        
        # 返回已处理的记录（key是video路径，value是结果）
        processed = {}
        for key, value in progress_data.items():
            if isinstance(value, dict):
                processed[key] = value
        
        print(f"📂 加载进度文件: {len(processed)} 条记录已处理")
        return processed
    
    except Exception as e:
        print(f"⚠️ 加载进度文件失败: {e}，将重新开始")
        return {}


def save_progress(progress_file: Path, processed_results: Dict[str, dict]) -> None:
    """保存进度到文件"""
    try:
        # 创建临时文件，然后原子性替换
        temp_file = progress_file.with_suffix('.json.tmp')
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump(processed_results, f, ensure_ascii=False, indent=2)
        
        # 原子性替换
        temp_file.replace(progress_file)
    except Exception as e:
        print(f"⚠️ 保存进度失败: {e}")


def clear_progress(progress_file: Path) -> None:
    """清理进度文件"""
    try:
        if progress_file.exists():
            progress_file.unlink()
            print(f"🧹 已清理进度文件: {progress_file}")
    except Exception as e:
        print(f"⚠️ 清理进度文件失败: {e}")


# ---------------- API 调用 ----------------
async def call_oss_chat(msg: List[Dict[str, str]], session: aiohttp.ClientSession) -> str:
    """异步调用 OSS Chat API"""
    retries = 8
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {INF_API_KEY}",
    }
    payload = {
        "model": INF_MODEL,
        "messages": msg,
        "temperature": EVAL_TEMPERATURE,
        "top_k": EVAL_TOP_K,
        "top_p": EVAL_TOP_P,
        "max_tokens": 8192,
    }
    
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)
            chat_url = get_chat_completions_url()
            async with session.post(
                chat_url,
                headers=headers,
                json=payload,
                timeout=timeout,
            ) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    raise RuntimeError(f"HTTP {resp.status}: {text[:200]}")
                
                data = await resp.json()
                content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
                if not isinstance(content, str):
                    raise ValueError("无有效 content 字符串")
                return content
                
        except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError, ValueError) as e:
            last_err = e
            if attempt < retries - 1:
                err = str(e).lower()
                print(f"[API Error] {e} -> 重试({attempt+1}/{retries})")
                if any(k in err for k in ("rate", "429", "quota")):
                    wait_s = 10
                elif any(k in err for k in ("timeout", "overload", "503", "502")):
                    wait_s = 5
                else:
                    wait_s = 3
                await asyncio.sleep(wait_s)
            else:
                print(f"[API Error] 重试失败: {e}")
        except Exception as e:
            raise RuntimeError(f"API 遇到未预期错误: {e}") from e
    
    return ""


# ---------------- JSON 解析 ----------------
def safe_json_loads(s: str) -> dict:
    """安全解析JSON，支持多种格式"""
    if not isinstance(s, str):
        return None
    
    txt = s.strip()
    if not txt:
        return None
    
    # 移除<|xxx|>标签和<think>...</think>
    txt = re.sub(r"<\|[^|]+\|>", "", txt)
    txt = re.sub(r"<think>[\s\S]*?</think>", "", txt, flags=re.IGNORECASE)
    
    # 提取```json和```之间的内容
    json_match = re.search(r"```json\s*\n(.*?)\n```", txt, re.DOTALL)
    if json_match:
        txt = json_match.group(1)
    else:
        # 尝试提取任何```包裹的内容
        code_match = re.search(r"```\s*\n?(.*?)\n?```", txt, re.DOTALL)
        if code_match:
            txt = code_match.group(1)
    
    # 提取第一个{到最后一个}
    first_brace = txt.find("{")
    last_brace = txt.rfind("}")
    if 0 <= first_brace < last_brace:
        txt_candidate = txt[first_brace: last_brace + 1]
    else:
        txt_candidate = txt
    
    # 尝试多种解析方式
    for variant in (txt_candidate, txt, s):
        if not variant or not variant.strip():
            continue
        
        # 方式1: 标准JSON
        try:
            result = json.loads(variant)
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            pass
        
        # 方式2: Python字面量
        try:
            result = ast.literal_eval(variant)
            if isinstance(result, dict):
                return result
        except (ValueError, SyntaxError):
            pass
        
        # 方式3: 修复常见JSON错误后再尝试
        try:
            # 移除可能的前缀文本
            fixed = re.sub(r'^[^{]*', '', variant)
            # 移除可能的后缀文本
            fixed = re.sub(r'}[^}]*$', '}', fixed)
            result = json.loads(fixed)
            if isinstance(result, dict):
                return result
        except:
            pass
    
    return None


# ---------------- 说话事件提取 ----------------
async def extract_talk_events(
    item_id: str,
    events: List[str],
    session: aiohttp.ClientSession,
    max_retries: int = 3
) -> dict:
    """从事件列表中提取包含说话内容的事件，带失败重试机制"""
    
    last_error = None
    last_response = None
    
    # 如果没有events，直接返回空结果
    if not events or not isinstance(events, list):
        return {
            "talk_events": [],
            "talk_events_count": 0
        }
    
    for attempt in range(max_retries):
        try:
            events_json = json.dumps(events, ensure_ascii=False, indent=2)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_PROMPT_TEMPLATE.format(events_json=events_json)}
            ]
            content = await call_oss_chat(messages, session)
            result = safe_json_loads(content) or {}
            
            # 检查必需字段
            if "talk_events" in result and "talk_events_count" in result:
                # 成功提取
                talk_events = result.get("talk_events", [])
                if not isinstance(talk_events, list):
                    talk_events = []
                
                return {
                    "talk_events": talk_events,
                    "talk_events_count": int(result.get("talk_events_count", len(talk_events))),
                }
            else:
                # 解析失败，记录错误并重试
                missing_fields = []
                if "talk_events" not in result:
                    missing_fields.append("talk_events")
                if "talk_events_count" not in result:
                    missing_fields.append("talk_events_count")
                
                last_error = f"缺少字段: {', '.join(missing_fields)}" if missing_fields else "解析失败"
                last_response = content
                
                print(f"[提取失败] {item_id[:80]}...")
                print(f"  尝试 {attempt + 1}/{max_retries}: {last_error}")
                print(f"  解析结果: {result}")
                print(f"  原始响应前500字符: {content[:500]}")
                
                if attempt < max_retries - 1:
                    # 等待后重试
                    await asyncio.sleep(2)
                    continue
        
        except Exception as e:
            last_error = str(e)
            print(f"[提取异常] {item_id} - 尝试 {attempt + 1}/{max_retries}: {last_error}")
            
            if attempt < max_retries - 1:
                await asyncio.sleep(2)
                continue
    
    # 所有重试都失败，返回空结果
    print(f"⚠️ {item_id} 提取失败: {last_error}")
    return {
        "talk_events": [],
        "talk_events_count": 0,
        "_error": f"重试{max_retries}次后仍失败: {last_error}",
    }


# ---------------- 主程序 ----------------
async def main():
    if len(sys.argv) < 2:
        print("用法: python core/extract-talk-events.py <输入JSONL文件> [输出JSONL文件] [--batch-size N] [--resume]")
        print("示例1: python core/extract-talk-events.py eval-data/data.jsonl")
        print("示例2: python core/extract-talk-events.py eval-data/data.jsonl eval-data/data_with_talk_events.jsonl")
        print("示例3: python core/extract-talk-events.py eval-data/data.jsonl --batch-size 100 --resume")
        sys.exit(1)
    
    # 解析参数
    input_jsonl = sys.argv[1]
    output_jsonl = None
    batch_size = 50  # 默认每批处理50条
    resume = False
    
    i = 2
    while i < len(sys.argv):
        arg = sys.argv[i]
        if arg == "--batch-size" and i + 1 < len(sys.argv):
            batch_size = int(sys.argv[i + 1])
            i += 2
        elif arg == "--resume":
            resume = True
            i += 1
        elif not arg.startswith("--"):
            output_jsonl = arg
            i += 1
        else:
            i += 1
    
    if output_jsonl is None:
        output_jsonl = input_jsonl.replace(".jsonl", "_with_talk_events.jsonl")
    
    print("="*60)
    print("说话事件提取工具 - 基于 GPT-OSS (支持断点续传)")
    print("="*60)
    print(f"输入文件: {input_jsonl}")
    print(f"输出文件: {output_jsonl}")
    print(f"批次大小: {batch_size}")
    print(f"断点续传: {'启用' if resume else '禁用'}")
    if USE_DYNAMIC_URL:
        print("使用端点: 动态负载均衡")
    else:
        print(f"使用端点: {INF_API_BASE.rstrip('/')}/chat/completions")
    print(f"使用模型: {INF_MODEL}")
    print("="*60)
    
    # 获取进度文件路径
    progress_file = get_progress_file_path(input_jsonl, output_jsonl)
    
    try:
        # 加载数据
        items = load_jsonl(input_jsonl)
        if not items:
            print("❌ 没有可处理的数据")
            sys.exit(1)
        
        # 加载进度（如果启用断点续传）
        processed_results = {}
        if resume:
            processed_results = load_progress(progress_file)
            if processed_results:
                print(f"📂 发现进度文件，已处理 {len(processed_results)} 条记录")
                print(f"   进度文件: {progress_file}")
        
        # 准备提取任务
        tasks_data = []
        for idx, item in enumerate(items):
            events = item.get("events", [])
            if not events:
                continue
            
            # 获取 video 路径作为唯一标识
            video_path = item.get("video", "")
            if not video_path:
                video_path = item.get("video_path", f"item_{idx}")
            
            # 如果已处理过，跳过
            if resume and video_path in processed_results:
                continue
            
            # 生成一个标识符用于日志
            item_id = item.get("metadata", video_path)
            if isinstance(item_id, list):
                item_id = item_id[0] if item_id else video_path
            
            tasks_data.append((idx, video_path, item_id, events))
        
        total_tasks = len(tasks_data)
        if total_tasks == 0:
            print(f"\n✅ 所有记录已处理完成！")
            # 合并结果并保存
            updated_items = []
            for item in items:
                updated_items.append(item.copy())
            
            # 从进度文件加载所有结果（根据video路径匹配）
            for idx, item in enumerate(items):
                video_path = item.get("video", item.get("video_path", f"item_{idx}"))
                if video_path in processed_results:
                    result = processed_results[video_path]
                    updated_items[idx]["talk_events"] = result.get("talk_events", [])
                    updated_items[idx]["talk_events_count"] = result.get("talk_events_count", 0)
                    if "_error" in result:
                        updated_items[idx]["_talk_events_error"] = result["_error"]
            
            save_jsonl(output_jsonl, updated_items)
            clear_progress(progress_file)
            sys.exit(0)
        
        print(f"\n✅ 准备处理 {total_tasks} 条记录的 events")
        if resume and processed_results:
            print(f"   已跳过 {len(processed_results)} 条已处理的记录")
        
        # 分批处理
        connector = aiohttp.TCPConnector(limit=0)
        timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)
        
        start_time = time.time()
        processed_count = 0
        
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            # 分批处理
            for batch_start in range(0, total_tasks, batch_size):
                batch_end = min(batch_start + batch_size, total_tasks)
                batch_tasks = tasks_data[batch_start:batch_end]
                
                print(f"\n🚀 处理批次 {batch_start//batch_size + 1}/{(total_tasks-1)//batch_size + 1} "
                      f"(记录 {batch_start+1}-{batch_end}/{total_tasks})")
                
                # 创建任务
                tasks = []
                for idx, video_path, item_id, events in batch_tasks:
                    tasks.append(extract_talk_events(item_id, events, session))
                
                try:
                    # 执行批次任务
                    batch_results = await asyncio.gather(*tasks, return_exceptions=True)
                    
                    # 处理异常和保存结果
                    for i, (result, (idx, video_path, item_id, events)) in enumerate(zip(batch_results, batch_tasks)):
                        if isinstance(result, Exception):
                            result = {
                                "talk_events": [],
                                "talk_events_count": 0,
                                "_error": str(result)
                            }
                        
                        # 保存到进度（使用video路径作为key）
                        processed_results[video_path] = result
                        processed_count += 1
                    
                    # 定期保存进度
                    save_progress(progress_file, processed_results)
                    
                    # 显示进度
                    elapsed = time.time() - start_time
                    rate = processed_count / elapsed if elapsed > 0 else 0
                    remaining = (total_tasks - processed_count) / rate if rate > 0 else 0
                    
                    print(f"   ✅ 批次完成 | 总进度: {processed_count}/{total_tasks} "
                          f"({processed_count/total_tasks*100:.1f}%) | "
                          f"速度: {rate:.2f} 条/秒 | 预计剩余: {remaining/60:.1f} 分钟")
                    
                except KeyboardInterrupt:
                    print(f"\n⚠️ 用户中断，已保存进度到: {progress_file}")
                    print(f"   下次运行使用 --resume 参数可继续处理")
                    save_progress(progress_file, processed_results)
                    sys.exit(0)
                except Exception as e:
                    print(f"❌ 批次处理失败: {e}")
                    traceback.print_exc()
                    # 保存当前进度
                    save_progress(progress_file, processed_results)
                    print(f"   进度已保存，可使用 --resume 参数继续处理")
                    sys.exit(1)
        
        # 合并所有结果
        print(f"\n📝 合并结果...")
        updated_items = []
        for item in items:
            updated_items.append(item.copy())
        
        # 根据video路径匹配结果
        for idx, item in enumerate(items):
            video_path = item.get("video", item.get("video_path", f"item_{idx}"))
            if video_path in processed_results:
                result = processed_results[video_path]
                updated_items[idx]["talk_events"] = result.get("talk_events", [])
                updated_items[idx]["talk_events_count"] = result.get("talk_events_count", 0)
                if "_error" in result:
                    updated_items[idx]["_talk_events_error"] = result["_error"]
        
        # 保存最终结果
        save_jsonl(output_jsonl, updated_items)
        
        # 清理进度文件
        clear_progress(progress_file)
        
        # 统计
        all_results_list = list(processed_results.values())
        success = [r for r in all_results_list if r.get("talk_events_count", 0) > 0 and "_error" not in r]
        failed = [r for r in all_results_list if "_error" in r]
        zero_talk = [r for r in all_results_list if r.get("talk_events_count", 0) == 0 and "_error" not in r]
        
        total_talk_events = sum(r.get("talk_events_count", 0) for r in all_results_list)
        total_time = time.time() - start_time
        
        # 计算有 events 的记录数
        records_with_events = sum(1 for item in items if item.get("events"))
        
        print("\n" + "="*60)
        print("提取统计")
        print("="*60)
        print(f"总记录数: {len(items)}")
        print(f"有 events 的记录数: {records_with_events}")
        print(f"处理记录数: {len(all_results_list)}")
        print(f"成功提取（有说话内容）: {len(success)}")
        print(f"无说话内容: {len(zero_talk)}")
        print(f"提取失败: {len(failed)}")
        print(f"总说话事件数: {total_talk_events}")
        if all_results_list:
            print(f"平均说话事件数: {total_talk_events / len(all_results_list):.2f}")
        if total_time > 0:
            print(f"总耗时: {total_time/60:.1f} 分钟")
            print(f"平均速度: {len(all_results_list)/total_time:.2f} 条/秒")
        print("="*60)
        
    except KeyboardInterrupt:
        print(f"\n⚠️ 用户中断")
        if 'processed_results' in locals() and processed_results:
            save_progress(progress_file, processed_results)
            print(f"   进度已保存到: {progress_file}")
            print(f"   下次运行使用 --resume 参数可继续处理")
        sys.exit(0)
    except Exception as e:
        print("\n--- 致命错误 ---")
        print(str(e))
        traceback.print_exc()
        if 'processed_results' in locals() and processed_results:
            save_progress(progress_file, processed_results)
            print(f"\n   进度已保存到: {progress_file}")
            print(f"   可使用 --resume 参数继续处理")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
