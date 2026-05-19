#!/usr/bin/env python3
"""
对话提取工具 - 从文本中提取说话人和对话内容

使用方法:
python core/extract-dialogues.py <输入JSONL文件> [输出JSON文件]

示例:
python core/extract-dialogues.py input.jsonl
python core/extract-dialogues.py input.jsonl output_dialogues.json
"""

import os
import sys
import re
import ast
import json
import asyncio
import traceback
from pathlib import Path
from typing import List, Dict, Optional

import aiohttp

# ============================ 配置 ============================
INF_API_KEY = os.getenv("INF_API_KEY", "m9/aCBFAy4sHzMD27018GKgHqCunpP+UtZawVRGg1O4=")
# 默认使用与 event-oss 相同的可用端点（避免 98qqgohodc... 连接失败）
INF_API_BASE = os.getenv("INF_API_BASE", "https://dckhjkhmh59ecakqkjjpjdge9mbadbbe.openapi-qb-ai.sii.edu.cn/v1")
INF_MODEL = os.getenv("INF_MODEL", "default")
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "300"))
EVAL_TEMPERATURE = float(os.getenv("EVAL_TEMPERATURE", "0"))
EVAL_TOP_P = float(os.getenv("EVAL_TOP_P", "1"))
EVAL_TOP_K = int(os.getenv("EVAL_TOP_K", "1"))
# 若端点使用自签名证书导致连接失败，可设置 INF_SSL_VERIFY=0 跳过校验（仅内网调试）
SSL_VERIFY = os.getenv("INF_SSL_VERIFY", "1").strip().lower() not in ("0", "false", "no")
CHAT_COMPLETIONS_URL = f"{INF_API_BASE.rstrip('/')}/chat/completions"
# =============================================================

# ---------------- 对话提取 Prompt ----------------
SYSTEM_PROMPT = """你是一个专业的对话提取专家。请从给定的文本中提取所有**实际说出的对话**。

**提取分析步骤：**
1. **第一步 - 整理说话逻辑**：
   - 通读全文，识别所有出现的人物角色
   - 按时间顺序梳理谁在什么时候说了什么
   - 明确每个说话人的在文本中具体描述，抓住人物核心特征
   - 识别同一个人在不同描述中的不同称呼（如"男子"和"他"可能是同一人）

2. **第二步 - 匹配说话人与对话**：
   - 找到明确的说话动词（"说道"、"回答"、"问道"、"喊道"等）
   - 确认说话动词前的主语（说话人），保持原文，不要翻译或改写
   - 提取说话动词后的引号内容或直接引语
   - 确保每条对话都能准确对应到具体的说话人

3. **第三步 - 提取对话**：
   - 只提取有明确说话人的对话
   - 保持原文，不改写
   - 按时间顺序排列

**重要提示：**
- 只提取有明确引号或"说道"、"回答"、"问道"等说话动词的内容
- **特别注意**：不要把"屏幕下方显示字幕"、"此时屏幕下方显示字幕"等字幕描述当作对话
- 必须有明确的说话人+说话动词，或者明确的引号对话
- 同一个人的不同称呼要统一，忠于文本原始描述（如都用"戴眼镜的男子"，不要一会儿"男子"一会儿"他"）

**提取示例：**

✅ 正确示例：
- 穿灰色帽衫的男子说道："你好" → speaker: "穿灰色帽衫的男子", content: "你好"
- 女士回答："是的" → speaker: "女士", content: "是的"
- "太棒了"，他大喊 → 需判断"他"是谁，如果是"戴眼镜的男子"，则speaker: "戴眼镜的男子"
- 字幕显示"公事公办"，男子说道："公办" → speaker: "男子", content: "公办"
- 嘴里发出"哎 哎 哎"的声音 → speaker: 具体的说话人, content: "哎 哎 哎"（拟声词也算）
- 他大声喊道："啊！" → speaker: 具体的说话人（需判断"他"是谁，如果判断不出来则称为男子/女子）, content: "啊！"

❌ 错误示例（不要提取）：
- 此时屏幕下方显示字幕"..." → 这只是字幕描述，不是对话
- 他指向前方似乎在争辩什么 → 没有具体对话内容
- 表情愤慨 → 这是动作描述，不是对话

"""

USER_PROMPT_TEMPLATE = """请仔细区分描述和对话，只提取有明确说话动词或引号的实际对话内容。直接输出JSON结果。
**输出格式（JSON）：**
```json
{{
  "dialogues": [
    {{"speaker": "说话人", "content": "对话内容"}},
    ...
  ],
  "total_count": 对话总数（整数）
}}
```

**输入文本：**
{text} 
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


def _extract_video_path(d: dict) -> Optional[str]:
    """提取视频路径，支持字符串或列表格式"""
    for key in ["video_path", "video", "id", "file_url", "file_path", "path"]:
        vp = d.get(key)
        if vp:
            # 处理列表格式：取第一个元素
            if isinstance(vp, list):
                if not vp:  # 空列表
                    continue
                vp = vp[0]
            
            # 处理字符串格式
            if isinstance(vp, str) and vp.strip():
                # 移除可能的 file:// 前缀
                vp = vp.strip()
                if vp.startswith("file://"):
                    vp = vp[7:]
                return vp
    
    return None


def _extract_text(d: dict) -> Optional[str]:
    """提取文本内容"""
    # 优先提取ground_truth
    for k in ("ground_truth", "ground_truth_en", "gt"):
        v = d.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    
    # 其次提取inference_result或annotation
    for k in ("inference_result", "generated_text", "annotation", "pred", "answer", "text", "caption", "output"):
        v = d.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
        elif isinstance(v, list) and v:
            for item in v:
                if isinstance(item, str) and item.strip():
                    return item.strip()
    
    return None


# ---------------- API 调用 ----------------
async def call_oss_chat(msg: List[Dict[str, str]], session: aiohttp.ClientSession) -> str:
    """异步调用 OSS Chat API"""
    retries = 5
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
            async with session.post(
                CHAT_COMPLETIONS_URL,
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

    # 全部重试仍失败：抛出异常，让上层得到真实错误（如连接失败），而不是被误判为解析失败
    if last_err is not None:
        raise last_err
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


# ---------------- 对话提取 ----------------
async def extract_dialogues_from_text(
    video_key: str,
    text: str,
    session: aiohttp.ClientSession,
    text_type: str = "unknown",
    line_index: Optional[int] = None,
    max_retries: int = 3
) -> dict:
    """从文本中提取对话，带失败重试机制。line_index 为输入 jsonl 中的行号，用于与 events 合并。"""
    
    last_error = None
    last_response = None
    
    for attempt in range(max_retries):
        try:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_PROMPT_TEMPLATE.format(text=text)}
            ]
            content = await call_oss_chat(messages, session)
            result = safe_json_loads(content) or {}
            
            # 检查必需字段
            if "dialogues" in result and "total_count" in result:
                # 成功提取
                out = {
                    "video": video_key,
                    "text_type": text_type,
                    "text": text,
                    "dialogues": result.get("dialogues", []),
                    "total_count": int(result.get("total_count", 0)),
                }
                if line_index is not None:
                    out["line_index"] = line_index
                return out
            else:
                # 解析失败，记录错误并重试
                missing_fields = []
                if "dialogues" not in result:
                    missing_fields.append("dialogues")
                if "total_count" not in result:
                    missing_fields.append("total_count")
                
                last_error = f"缺少字段: {', '.join(missing_fields)}" if missing_fields else "解析失败"
                last_response = content
                
                print(f"[提取失败] {video_key[:80]}...")
                print(f"  尝试 {attempt + 1}/{max_retries}: {last_error}")
                print(f"  解析结果: {result}")
                print(f"  原始响应前500字符: {content[:500]}")
                
                if attempt < max_retries - 1:
                    # 等待后重试
                    await asyncio.sleep(2)
                    continue
        
        except Exception as e:
            last_error = str(e)
            print(f"[提取异常] {video_key} - 尝试 {attempt + 1}/{max_retries}: {last_error}")
            
            if attempt < max_retries - 1:
                await asyncio.sleep(2)
                continue
    
    # 所有重试都失败
    out = {
        "video": video_key,
        "text_type": text_type,
        "text": text[:200] + "..." if len(text) > 200 else text,
        "error": f"重试{max_retries}次后仍失败: {last_error}",
        "raw_response": (last_response or "")[:500]
    }
    if line_index is not None:
        out["line_index"] = line_index
    return out


# ---------------- 主程序 ----------------
async def main():
    if len(sys.argv) < 2:
        print("用法: python core/extract-dialogues.py <输入JSONL文件> [输出JSON文件]")
        print("示例1: python core/extract-dialogues.py input.jsonl")
        print("示例2: python core/extract-dialogues.py input.jsonl output_dialogues.json")
        sys.exit(1)
    
    input_jsonl = sys.argv[1]
    output_json = sys.argv[2] if len(sys.argv) >= 3 else input_jsonl.replace(".jsonl", "_dialogues.json")
    
    print("="*60)
    print("对话提取工具 - 基于 GPT-OSS")
    print("="*60)
    print(f"输入文件: {input_jsonl}")
    print(f"输出文件: {output_json}")
    print(f"使用端点: {CHAT_COMPLETIONS_URL}")
    print(f"使用模型: {INF_MODEL}")
    print("="*60)
    
    try:
        # 加载数据
        items = load_jsonl(input_jsonl)
        if not items:
            print("❌ 没有可处理的数据")
            sys.exit(1)
        
        # 准备提取任务（保留 line_index 便于与 events 合并）
        tasks_data = []
        for idx, item in enumerate(items):
            video_key = _extract_video_path(item) or f"item_{len(tasks_data)}"
            text = _extract_text(item)
            
            if not text:
                print(f"⚠️ 跳过（无文本）: {video_key}")
                continue
            
            # 判断文本类型
            text_type = "ground_truth" if any(k in item for k in ("ground_truth", "gt")) else "prediction"
            tasks_data.append((idx, video_key, text, text_type))
        
        print(f"\n✅ 准备提取 {len(tasks_data)} 个文本的对话")
        
        # 异步并发提取（SSL 校验可由 INF_SSL_VERIFY=0 关闭，用于自签名证书）
        print(f"🚀 开始异步提取对话...")
        print(f"   请求 URL: {CHAT_COMPLETIONS_URL} (SSL 校验: {'开' if SSL_VERIFY else '关'})")
        
        connector = aiohttp.TCPConnector(limit=0, ssl=SSL_VERIFY)
        timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)
        
        results = []
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            tasks = []
            for idx, video_key, text, text_type in tasks_data:
                tasks.append(extract_dialogues_from_text(video_key, text, session, text_type, line_index=idx))
            
            try:
                results = await asyncio.gather(*tasks, return_exceptions=True)
                # 处理异常
                for i, (result, task_tup) in enumerate(zip(results, tasks_data)):
                    if isinstance(result, Exception):
                        idx, video_key, text, text_type = task_tup
                        results[i] = {
                            "video": video_key,
                            "text_type": text_type,
                            "line_index": idx,
                            "error": str(result)
                        }
            except Exception as e:
                print(f"❌ 批量提取失败: {e}")
                sys.exit(1)
        
        # 保存结果
        try:
            with open(output_json, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"\n✅ 结果已保存: {output_json}")
        except Exception as e:
            print(f"❌ 保存失败: {e}")
        
        # 统计
        success = [r for r in results if "dialogues" in r]
        failed = [r for r in results if "error" in r]
        
        total_dialogues = sum(r.get("total_count", 0) for r in success)
        
        print("\n====== 提取统计 ======")
        print(f"总文本数: {len(tasks_data)}")
        print(f"成功提取: {len(success)}")
        print(f"提取失败: {len(failed)}")
        print(f"总对话数: {total_dialogues}")
        if success:
            print(f"平均对话数: {total_dialogues / len(success):.2f}")
        print("====================")
        
    except KeyboardInterrupt:
        print("\n--- 中断 ---")
        sys.exit(0)
    except Exception as e:
        print("\n--- 致命错误 ---")
        print(str(e))
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
