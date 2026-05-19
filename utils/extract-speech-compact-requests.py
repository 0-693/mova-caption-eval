#!/usr/bin/env python3
"""
精简版对话提取工具 (使用 requests 而非 openai 库)
从 JSONL 输入中提取对话，添加 speech 字段后输出到新 JSONL
"""

import json
import os
import logging
import re
import ast
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Optional, Any
from tqdm import tqdm

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# =============================================================================
# API 配置
# =============================================================================
API_BASE = "https://qck5h5qmedjocpagmchhmekgddhecdmc.openapi-qb.sii.edu.cn/v1"
API_KEY = "m9/aCBFAy4sHzMD27018GKgHqCunpP+UtZawVRGg1O4="
MODEL = "gpt-oss-120-lyz"
MAX_WORKERS = 64

# =============================================================================
# LLM Prompt
# =============================================================================
SYSTEM_PROMPT = """你是一个专业的对话提取专家。请从给定的文本中提取所有**实际说出的对话**。

说话人标注规则（关键）：
1. 对同一人使用一致的标签
   - 正确：同一个旁白始终用"旁白"标注
   - 错误：同一个旁白混用"旁白"、"男性旁白"、"narrator"
2. 优先使用具体描述而非泛指：
   - 正确："白发女子"、"穿红衣的男子"、"猪猪侠"
   - 错误："另一个角色"、"某人"、"someone"
3. 使用角色名称（如果提及）："韩立"、"猪猪侠"、"Hedge"
4. 说话人标签必须与描述语言保持一致

内容提取规则：
1. 提取引号内的准确说话内容
2. 保持原始语言（不要翻译）
3. 仅当完全没有任何说话/对话时返回 []

**重要提示：**
- 只提取有明确引号或"说道"、"回答"、"问道"等说话动词的内容
- **特别注意**：不要把"屏幕下方显示字幕"、"此时屏幕下方显示字幕"等字幕描述当作对话
- 必须有明确的说话人+说话动词，或者明确的引号对话

输出格式（JSON数组）：
[{"speaker": "说话人描述", "content": "说话内容"}, ...]"""

USER_PROMPT_TEMPLATE = """从以下视频描述中提取所有说话内容（对话、旁白、画外音）：

{caption}

JSON output:"""


# =============================================================================
# 使用 requests 调用 API (替代 openai 库)
# =============================================================================
def call_llm_api(text: str) -> str:
    """
    使用 requests 直接调用 LLM API
    
    Args:
        text: 输入文本
    
    Returns:
        str: API 返回的文本内容
    """
    url = f"{API_BASE}/chat/completions"
    
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT_TEMPLATE.format(caption=text)}
        ],
        "max_tokens": 8192,
        "temperature": 0.0
    }
    
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=180)
        response.raise_for_status()
        
        result = response.json()
        return result["choices"][0]["message"]["content"].strip()
        
    except Exception as e:
        logger.warning(f"API 调用失败: {e}")
        raise


# =============================================================================
# JSON 解析 (增强版 - 使用栈匹配提取完整 JSON)
# =============================================================================
def extract_top_level_jsons(text: str) -> List[str]:
    """提取所有顶层的JSON对象"""
    results = []
    i = 0
    while i < len(text):
        if text[i] == '{':
            stack = []
            start = i
            j = i
            in_string = False
            escape = False

            while j < len(text):
                char = text[j]

                if char == '"' and not escape:
                    in_string = not in_string
                elif char == '\\' and not escape:
                    escape = True
                    j += 1
                    continue

                if not in_string:
                    if char == '{':
                        stack.append('{')
                    elif char == '}':
                        if stack:
                            stack.pop()
                            if not stack:
                                json_str = text[start:j+1]
                                results.append(json_str)
                                i = j + 1
                                break

                escape = False
                j += 1

            if stack:
                i += 1
        elif text[i] == '[':
            # 处理 JSON 数组
            stack = []
            start = i
            j = i
            in_string = False
            escape = False

            while j < len(text):
                char = text[j]

                if char == '"' and not escape:
                    in_string = not in_string
                elif char == '\\' and not escape:
                    escape = True
                    j += 1
                    continue

                if not in_string:
                    if char == '[':
                        stack.append('[')
                    elif char == ']':
                        if stack:
                            stack.pop()
                            if not stack:
                                json_str = text[start:j+1]
                                results.append(json_str)
                                i = j + 1
                                break

                escape = False
                j += 1

            if stack:
                i += 1
        else:
            i += 1

    return results


def parse_json_response(response: str) -> Any:
    """安全解析JSON，提取所有顶层JSON对象并返回最后一个"""
    if not isinstance(response, str):
        return []

    txt = response.strip()

    # 移除所有<|xxx|>标签
    txt = re.sub(r"<\|[^|]+\|>", "", txt)

    # 提取```json和```之间的内容
    json_match = re.search(r"```json\s*\n(.*?)\n```", txt, re.DOTALL)
    if json_match:
        txt = json_match.group(1)
    else:
        code_match = re.search(r"```\s*\n(.*?)\n```", txt, re.DOTALL)
        if code_match:
            txt = code_match.group(1)

    # 使用栈匹配提取所有顶层的完整JSON对象
    json_candidates = extract_top_level_jsons(txt)

    # 如果没有找到，尝试简单的首尾匹配
    if not json_candidates:
        first_brace = txt.find("{")
        last_brace = txt.rfind("}")
        if 0 <= first_brace < last_brace:
            json_candidates = [txt[first_brace: last_brace + 1]]
        
        # 尝试数组格式
        first_bracket = txt.find("[")
        last_bracket = txt.rfind("]")
        if 0 <= first_bracket < last_bracket:
            json_candidates.append(txt[first_bracket: last_bracket + 1])

    # 从后往前尝试解析
    for json_str in reversed(json_candidates):
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            try:
                return ast.literal_eval(json_str)
            except (ValueError, SyntaxError):
                continue

    return []


# =============================================================================
# 对话提取
# =============================================================================
def extract_speech(text: str) -> List[Dict[str, str]]:
    """
    使用 LLM 提取对话
    
    Args:
        text: 输入文本
    
    Returns:
        List[Dict]: [{"speaker": "...", "content": "..."}, ...]
    """
    if not text or not text.strip():
        return []
    
    try:
        raw_response = call_llm_api(text)
        parsed = parse_json_response(raw_response)
        
        # Handle different response formats
        if isinstance(parsed, list):
            dialogues = parsed
        elif isinstance(parsed, dict):
            dialogues = parsed.get("dialogues", parsed.get("result", []))
            if not isinstance(dialogues, list):
                dialogues = []
        else:
            dialogues = []
        
        # Validate structure
        result = []
        for d in dialogues:
            if isinstance(d, dict) and "speaker" in d and "content" in d:
                result.append({"speaker": d["speaker"], "content": d["content"]})
        
        return result
        
    except Exception as e:
        logger.warning(f"提取失败: {e}")
        return []


# =============================================================================
# 文本提取
# =============================================================================
def extract_text_from_item(item: dict) -> Optional[str]:
    """从 JSONL 记录中提取文本"""
    # 优先提取 ground_truth
    for key in ["ground_truth", "ground_truth_en", "gt"]:
        if key in item and isinstance(item[key], str) and item[key].strip():
            return item[key].strip()
    
    # 其次提取 inference_result 或其他字段
    for key in ["inference_result", "gemini3pro_caption", "caption", "text", "annotation", "pred"]:
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        elif isinstance(value, dict):
            # 处理嵌套结构，如 {"caption": "..."}
            if "caption" in value and isinstance(value["caption"], str):
                return value["caption"].strip()
    
    return None


# =============================================================================
# 数据处理
# =============================================================================
def load_jsonl(filepath: str) -> List[dict]:
    """加载 JSONL 文件"""
    items = []
    if not os.path.exists(filepath):
        logger.error(f"文件不存在: {filepath}")
        return items
    
    with open(filepath, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            try:
                items.append(json.loads(line))
            except Exception as e:
                logger.warning(f"第 {line_num} 行解析失败: {e}")
                continue
    
    logger.info(f"✅ 加载 {len(items)} 条记录")
    return items


def save_jsonl(items: List[dict], filepath: str):
    """保存 JSONL 文件"""
    with open(filepath, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    logger.info(f"✅ 保存 {len(items)} 条记录到 {filepath}")


def process_item(args):
    """处理单个记录"""
    idx, item = args
    
    # 提取文本
    text = extract_text_from_item(item)
    if not text:
        logger.warning(f"样本 {idx}: 未找到有效文本字段")
        return idx, item, []
    
    # 提取对话
    speech = extract_speech(text)
    
    return idx, item, speech


# =============================================================================
# 主函数
# =============================================================================
def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="从 JSONL 提取对话，添加 speech 字段 (使用 requests)")
    parser.add_argument("input_jsonl", type=str, help="输入 JSONL 文件路径")
    parser.add_argument("output_jsonl", type=str, help="输出 JSONL 文件路径")
    parser.add_argument("--max_workers", type=int, default=MAX_WORKERS, help=f"并发数 (默认: {MAX_WORKERS})")
    parser.add_argument("--limit", type=int, default=None, help="限制处理前 N 条记录 (用于测试)")
    
    args = parser.parse_args()
    
    # 加载数据
    logger.info(f"加载输入文件: {args.input_jsonl}")
    items = load_jsonl(args.input_jsonl)
    
    if not items:
        logger.error("未加载到任何数据，退出")
        return
    
    if args.limit:
        items = items[:args.limit]
        logger.info(f"限制处理前 {args.limit} 条记录")
    
    # 并发处理
    logger.info(f"开始提取对话 (max_workers={args.max_workers})...")
    
    tasks = [(idx, item) for idx, item in enumerate(items)]
    results = [None] * len(tasks)
    
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        future_to_idx = {executor.submit(process_item, task): task[0] for task in tasks}
        
        for future in tqdm(as_completed(future_to_idx), total=len(tasks), desc="提取对话"):
            idx, item, speech = future.result()
            # 添加 speech 字段
            item["speech"] = speech
            results[idx] = item
    
    # 统计
    total_with_speech = sum(1 for r in results if r and len(r.get("speech", [])) > 0)
    total_without_speech = len(results) - total_with_speech
    
    logger.info(f"\n{'='*50}")
    logger.info(f"提取完成:")
    logger.info(f"  总样本数: {len(results)}")
    logger.info(f"  有对话: {total_with_speech}")
    logger.info(f"  无对话: {total_without_speech}")
    logger.info(f"{'='*50}\n")
    
    # 保存结果
    save_jsonl(results, args.output_jsonl)
    logger.info(f"✅ 完成！输出文件: {args.output_jsonl}")


if __name__ == "__main__":
    main()
