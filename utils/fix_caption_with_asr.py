#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用 ASR 结果修正 Caption 中的说话内容（开头和结尾）
策略：
1. 只修正 dialog 第一个元素的开头、最后一个元素的结尾；匹配上的不修改。
2. 第一句与 ASR 无匹配时：将 caption 中第一句 dialog 删除（替换为空 ""），相当于从开头到锚点处用空替换。
3. 只有 caption 有修改的才算修正。
4. 一致性：修正时，caption 中被替换的内容能包含 asr 的算一致，不能包含的算不一致；删除算不一致。
5. 详细 JSON 只输出修正过的记录。

用法: python fix_caption_with_asr.py --input input.jsonl --output output.jsonl
"""

import os
import sys
import json
import argparse
import re
from typing import Tuple, Dict, Optional


def normalize_text(text: str) -> str:
    """标准化文本：去除标点符号、空格，便于匹配"""
    # 保留中英文字符和数字，去除其他字符
    text = re.sub(r'[^\w\s]', '', text)
    # 去除多余空格
    text = re.sub(r'\s+', '', text)
    return text


def find_longest_prefix_match(source: str, target: str, min_len: int = 2) -> Tuple[int, int]:
    """
    从 source 开头开始，找到能在 target 中匹配的最长前缀
    返回: (source_end_pos, target_match_pos) - 标准化文本中的位置
    """
    source_norm = normalize_text(source)
    target_norm = normalize_text(target)
    
    if not source_norm or not target_norm:
        return -1, -1
    
    best_source_end = -1
    best_target_pos = -1
    
    # 从短到长尝试匹配
    for end in range(min_len, len(source_norm) + 1):
        prefix = source_norm[:end]
        pos = target_norm.find(prefix)
        
        if pos != -1:
            best_source_end = end
            best_target_pos = pos
        elif best_source_end != -1:
            # 找不到更长的了，停止
            break
    
    return best_source_end, best_target_pos


def find_longest_anchor_from_start(dialog_text: str, asr_text: str, min_len: int = 2) -> Tuple[int, int, int]:
    """
    找到 dialog 与 ASR 的「从开头对齐」的最长锚点子串。
    即：找最长子串 S，S 在 dialog 的某位置 p 出现、在 ASR 的某位置 q 出现，
    用 ASR[0:q+len(S)] 替换 dialog[0:p+len(S)]（锚点前的内容用 ASR 开头替换）。
    返回: (dialog_norm_end, asr_norm_end, anchor_len) 标准化文本中的结束位置与锚长，
          若未找到返回 (-1, -1, -1)。
    """
    dialog_norm = normalize_text(dialog_text)
    asr_norm = normalize_text(asr_text)
    
    if not dialog_norm or not asr_norm:
        return -1, -1, -1
    
    best_anchor_len = 0
    best_dialog_end = -1
    best_asr_end = -1
    
    # 枚举 dialog 中每个起始位置 p，找从 p 起的最长子串在 asr_norm 中出现
    for p in range(0, len(dialog_norm) - min_len + 1):
        for L in range(len(dialog_norm) - p, min_len - 1, -1):  # L 从长到短
            sub = dialog_norm[p : p + L]
            q = asr_norm.find(sub)
            if q != -1:
                if L > best_anchor_len:
                    best_anchor_len = L
                    best_dialog_end = p + L
                    best_asr_end = q + L
                break
    
    if best_anchor_len == 0:
        return -1, -1, -1
    return best_dialog_end, best_asr_end, best_anchor_len


def build_norm_to_orig_map(text: str):
    """建立标准化文本到原始文本的位置映射"""
    mapping = []
    for i, c in enumerate(text):
        if normalize_text(c):
            mapping.append(i)
    return mapping


def fix_text_prefix(asr_text: str, dialog_text: str, min_len: int = 2) -> Tuple[str, Dict]:
    """
    用 ASR 开头修正 Dialog 文本开头。
    在 dialog 与 ASR 中找最长公共子串作为锚点，用 ASR 从开头到该锚点替换 dialog 从开头到该锚点。
    例如：dialog「爱情就是...一旦在...」、ASR「永远实现 一旦在...」→ 锚点「一旦」→ 替换为「永远实现 一旦在...」
    """
    dialog_norm_end, asr_norm_end, _ = find_longest_anchor_from_start(dialog_text, asr_text, min_len)
    
    if dialog_norm_end == -1:
        return dialog_text, {
            "success": False,
            "reason": "no_match",
            "asr_part": "",
            "dialog_replaced": "",
        }
    
    asr_map = build_norm_to_orig_map(asr_text)
    dialog_map = build_norm_to_orig_map(dialog_text)
    
    if asr_norm_end > len(asr_map) or dialog_norm_end > len(dialog_map):
        return dialog_text, {"success": False, "reason": "mapping_error"}
    
    asr_orig_end = asr_map[asr_norm_end - 1] + 1 if asr_norm_end > 0 else len(asr_text)
    dialog_orig_end = dialog_map[dialog_norm_end - 1] + 1 if dialog_norm_end > 0 else len(dialog_text)
    
    asr_prefix = asr_text[:asr_orig_end]
    dialog_replaced = dialog_text[:dialog_orig_end]
    
    fixed_text = asr_prefix + dialog_text[dialog_orig_end:]
    
    return fixed_text, {
        "success": True,
        "asr_part": asr_prefix,
        "dialog_replaced": dialog_replaced,
    }


def fix_text_suffix(asr_text: str, dialog_text: str, min_len: int = 2) -> Tuple[str, Dict]:
    """
    用 ASR 结尾修正 Dialog 文本结尾。
    反转后与 fix_text_prefix 相同逻辑：找最长锚点，用 ASR 从锚点到结尾替换 dialog 从锚点到结尾。
    """
    asr_rev = asr_text[::-1]
    dialog_rev = dialog_text[::-1]
    
    dialog_rev_norm_end, asr_rev_norm_end, _ = find_longest_anchor_from_start(dialog_rev, asr_rev, min_len)
    
    if dialog_rev_norm_end == -1:
        return dialog_text, {
            "success": False,
            "reason": "no_match",
            "asr_part": "",
            "dialog_replaced": "",
        }
    
    asr_rev_map = build_norm_to_orig_map(asr_rev)
    dialog_rev_map = build_norm_to_orig_map(dialog_rev)
    
    if asr_rev_norm_end > len(asr_rev_map) or dialog_rev_norm_end > len(dialog_rev_map):
        return dialog_text, {"success": False, "reason": "mapping_error"}
    
    asr_rev_orig_end = asr_rev_map[asr_rev_norm_end - 1] + 1 if asr_rev_norm_end > 0 else len(asr_rev)
    dialog_rev_orig_end = dialog_rev_map[dialog_rev_norm_end - 1] + 1 if dialog_rev_norm_end > 0 else len(dialog_rev)
    
    asr_suffix_rev = asr_rev[:asr_rev_orig_end]
    asr_suffix = asr_suffix_rev[::-1]
    
    # 在原始未反转 dialog 中的起始位置
    dialog_orig_start = len(dialog_text) - dialog_rev_orig_end
    dialog_replaced = dialog_text[dialog_orig_start:]
    
    fixed_text = dialog_text[:dialog_orig_start] + asr_suffix
    
    return fixed_text, {
        "success": True,
        "asr_part": asr_suffix,
        "dialog_replaced": dialog_replaced,
    }


def replace_in_caption(caption: str, old_text: str, new_text: str) -> Tuple[str, Dict]:
    """
    在 caption 中找到并替换文本
    返回: (new_caption, info)
    """
    # 尝试直接匹配
    if old_text in caption:
        new_caption = caption.replace(old_text, new_text, 1)  # 只替换第一个
        return new_caption, {
            "success": True,
            "method": "exact_match",
            "old": old_text,
            "new": new_text,
        }
    
    # 尝试标准化匹配
    old_norm = normalize_text(old_text)
    caption_norm = normalize_text(caption)
    
    pos = caption_norm.find(old_norm)
    if pos == -1:
        return caption, {
            "success": False,
            "reason": "not_found_in_caption",
            "old": old_text,
            "new": new_text,
        }
    
    # 建立映射找到原始位置
    caption_map = build_norm_to_orig_map(caption)
    
    if pos >= len(caption_map) or pos + len(old_norm) - 1 >= len(caption_map):
        return caption, {
            "success": False,
            "reason": "mapping_error",
        }
    
    start = caption_map[pos]
    end = caption_map[pos + len(old_norm) - 1] + 1
    
    old_in_caption = caption[start:end]
    new_caption = caption[:start] + new_text + caption[end:]
    
    return new_caption, {
        "success": True,
        "method": "normalized_match",
        "old": old_in_caption,
        "new": new_text,
        "position": (start, end),
    }


def fix_first_dialog_with_deletion(asr_text: str, dialog_list: list, min_len: int = 2) -> Tuple[list, Dict]:
    """
    修正第一个能匹配的 dialog，并删除之前所有无法匹配的 dialog。
    
    返回: (fixed_dialogs_with_replacements, info)
        - fixed_dialogs_with_replacements: [(original_dialog, fixed_dialog, should_delete), ...]
        - info: 详细信息
    """
    if not dialog_list:
        return [], {"success": False, "reason": "no_dialog"}
    
    # 尝试每一句 dialog，找到第一个能与 ASR 匹配的
    for idx, dialog_item in enumerate(dialog_list):
        dialog_text = dialog_item.get("content", "").strip()
        if not dialog_text:
            continue
        
        # 尝试找锚点
        dialog_norm_end, asr_norm_end, anchor_len = find_longest_anchor_from_start(dialog_text, asr_text, min_len)
        
        if dialog_norm_end != -1:
            # 找到锚点！这是第一个能匹配的 dialog
            asr_map = build_norm_to_orig_map(asr_text)
            dialog_map = build_norm_to_orig_map(dialog_text)
            
            if asr_norm_end > len(asr_map) or dialog_norm_end > len(dialog_map):
                continue
            
            asr_orig_end = asr_map[asr_norm_end - 1] + 1 if asr_norm_end > 0 else len(asr_text)
            dialog_orig_end = dialog_map[dialog_norm_end - 1] + 1 if dialog_norm_end > 0 else len(dialog_text)
            
            asr_prefix = asr_text[:asr_orig_end]
            dialog_replaced = dialog_text[:dialog_orig_end]
            fixed_text = asr_prefix + dialog_text[dialog_orig_end:]
            
            # 构建结果
            result = []
            # 前 idx 句都要删除
            for i in range(idx):
                result.append((dialog_list[i].get("content", "").strip(), "", True))  # (original, fixed, should_delete)
            
            # 当前句替换
            result.append((dialog_text, fixed_text, False))
            
            return result, {
                "success": True,
                "matched_dialog_index": idx,
                "asr_part": asr_prefix,
                "dialog_replaced": dialog_replaced,
                "deleted_count": idx,
            }
    
    # 所有句子都无法匹配：删除第一句
    return [(dialog_list[0].get("content", "").strip(), "", True)], {
        "success": False,
        "reason": "no_match_at_all",
        "deleted_count": 1,
    }


def process_item(item: dict, min_match_len: int = 2) -> Tuple[dict, Dict]:
    """
    处理单条记录：修正第一个能匹配的 dialog（并删除之前的），修正最后一句 dialog 的结尾
    返回: (new_item, detail_log)
    """
    detail_log = {
        "video_path": item.get("videos", [None])[0] if "videos" in item else item.get("video_path"),
        "asr": item.get("asr", ""),
        "caption_original": item.get("caption", ""),
        "dialog_original": item.get("dialog", []),
        "first_dialogs_fix": {},
        "last_sentence_fix": {},
        "caption_final": "",
        "stats": {
            "first_caption_replaced": False,
            "first_consistent": False,
            "last_caption_replaced": False,
            "last_consistent": False,
            "caption_modified": False,
        }
    }
    
    asr = item.get("asr", "").strip()
    caption = item.get("caption", "").strip()
    dialog_list = item.get("dialog", [])
    
    if not asr or not caption or not dialog_list:
        detail_log["caption_final"] = caption
        detail_log["stats"]["skip_reason"] = "missing_data"
        return item, detail_log
    
    new_caption = caption
    
    # 1. 修正第一个能匹配的 dialog（并删除之前的）
    fixed_dialogs, first_info = fix_first_dialog_with_deletion(asr, dialog_list, min_match_len)
    detail_log["first_dialogs_fix"] = first_info
    detail_log["first_dialogs_replacements"] = []
    
    if fixed_dialogs:
        any_replaced = False
        for original, fixed, should_delete in fixed_dialogs:
            if not original:
                continue
            
            new_text = fixed if not should_delete else ""
            if original != new_text:
                new_caption, replace_info = replace_in_caption(new_caption, original, new_text)
                detail_log["first_dialogs_replacements"].append({
                    "original": original,
                    "fixed": new_text,
                    "deleted": should_delete,
                    "replace_info": replace_info,
                })
                
                if replace_info.get("success"):
                    any_replaced = True
                    if should_delete:
                        detail_log["stats"]["first_consistent"] = False
                    else:
                        caption_old = replace_info.get("old", "")
                        asr_part = first_info.get("asr_part", "")
                        detail_log["stats"]["first_consistent"] = (
                            asr_part and normalize_text(caption_old).find(normalize_text(asr_part)) != -1
                        )
        
        detail_log["stats"]["first_caption_replaced"] = any_replaced
    
    # 2. 修正最后一句话的结尾
    last_dialog = dialog_list[-1].get("content", "").strip()
    if last_dialog:
        detail_log["last_sentence_original"] = last_dialog
        
        last_fixed, suffix_info = fix_text_suffix(asr, last_dialog, min_match_len)
        detail_log["last_sentence_fix"] = suffix_info
        detail_log["last_sentence_fixed"] = last_fixed
        
        if suffix_info.get("success") and last_fixed != last_dialog:
            new_caption, replace_info = replace_in_caption(new_caption, last_dialog, last_fixed)
            detail_log["last_caption_replacement"] = replace_info
            
            if replace_info.get("success"):
                detail_log["stats"]["last_caption_replaced"] = True
                caption_old = replace_info.get("old", "")
                asr_part = suffix_info.get("asr_part", "")
                detail_log["stats"]["last_consistent"] = (
                    asr_part and normalize_text(caption_old).find(normalize_text(asr_part)) != -1
                )
    
    detail_log["caption_final"] = new_caption
    detail_log["stats"]["caption_modified"] = new_caption != caption
    
    # 更新 item
    new_item = dict(item)
    new_item["caption"] = new_caption
    new_item["caption_original"] = caption
    
    return new_item, detail_log


def main():
    parser = argparse.ArgumentParser(description="使用 ASR 结果修正 Caption 中的说话内容（仅第一句和最后一句）")
    parser.add_argument("--input", required=True, help="输入 JSONL 文件路径")
    parser.add_argument("--output", required=True, help="输出 JSONL 文件路径")
    parser.add_argument("--min-match-len", type=int, default=2, help="最小匹配长度（默认: 2）")
    parser.add_argument("--detail-output", help="详细替换过程输出文件路径（JSON，可选）")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"❌ 错误：输入文件不存在 {args.input}")
        sys.exit(1)
    
    # 读取输入
    print(f"📂 加载输入文件: {args.input}")
    data_list = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    data_list.append(json.loads(line))
                except json.JSONDecodeError as e:
                    print(f"⚠️ 第 {line_num} 行 JSON 解析失败: {e}")
                    continue
    
    print(f"✅ 加载了 {len(data_list)} 条记录")
    
    # 处理每条记录
    print(f"🔄 开始处理...")
    results = []
    detail_logs = []
    stats = {
        "total": len(data_list),
        "skipped": 0,
        "corrected": 0,  # caption 有修改的记录数
        "first_caption_replaced": 0,
        "first_consistent": 0,
        "first_inconsistent": 0,
        "first_deleted_dialogs": 0,  # 删除的 dialog 句子总数
        "last_caption_replaced": 0,
        "last_consistent": 0,
        "last_inconsistent": 0,
    }
    
    for idx, item in enumerate(data_list):
        new_item, detail_log = process_item(item, args.min_match_len)
        detail_log["index"] = idx
        results.append(new_item)
        detail_logs.append(detail_log)
        
        item_stats = detail_log["stats"]
        
        if "skip_reason" in item_stats:
            stats["skipped"] += 1
            continue
        
        # 只有 caption 有修改的才算修正
        if not item_stats.get("caption_modified"):
            continue
        
        stats["corrected"] += 1
        
        if item_stats.get("first_caption_replaced"):
            stats["first_caption_replaced"] += 1
            if item_stats.get("first_consistent"):
                stats["first_consistent"] += 1
            else:
                stats["first_inconsistent"] += 1
            
            # 统计删除的句子数
            deleted_count = detail_log.get("first_dialogs_fix", {}).get("deleted_count", 0)
            stats["first_deleted_dialogs"] += deleted_count
        
        if item_stats.get("last_caption_replaced"):
            stats["last_caption_replaced"] += 1
            if item_stats.get("last_consistent"):
                stats["last_consistent"] += 1
            else:
                stats["last_inconsistent"] += 1
    
    # 写入输出
    print(f"💾 写入输出文件: {args.output}")
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    
    # 打印统计
    valid_count = stats["total"] - stats["skipped"]
    print("\n" + "=" * 60)
    print("📊 处理统计:")
    print(f"  总记录数: {stats['total']}")
    print(f"  跳过: {stats['skipped']}")
    print(f"  有效处理: {valid_count}")
    print(f"  修正记录数（caption 有修改）: {stats['corrected']} ({stats['corrected']/valid_count*100:.1f}%)" if valid_count else "  修正记录数: 0")
    
    if stats["corrected"] > 0:
        print(f"\n  开头修正（找第一个能匹配的 dialog，删除之前的）:")
        print(f"    - Caption 替换成功: {stats['first_caption_replaced']} ({stats['first_caption_replaced']/stats['corrected']*100:.1f}%)")
        print(f"      · 一致（caption 能包含 asr）: {stats['first_consistent']} ({stats['first_consistent']/stats['corrected']*100:.1f}%)")
        print(f"      · 不一致（含删除）: {stats['first_inconsistent']} ({stats['first_inconsistent']/stats['corrected']*100:.1f}%)")
        print(f"    - 删除的 dialog 句子总数: {stats['first_deleted_dialogs']}")
        
        print(f"\n  结尾修正:")
        print(f"    - Caption 替换成功: {stats['last_caption_replaced']} ({stats['last_caption_replaced']/stats['corrected']*100:.1f}%)")
        print(f"      · 一致: {stats['last_consistent']} ({stats['last_consistent']/stats['corrected']*100:.1f}%)")
        print(f"      · 不一致: {stats['last_inconsistent']} ({stats['last_inconsistent']/stats['corrected']*100:.1f}%)")
    
    print("=" * 60)
    
    # 保存详细替换过程（只输出修正过的记录）
    if args.detail_output:
        corrected_logs = [log for log in detail_logs if log.get("stats", {}).get("caption_modified")]
        detail_report = {
            "summary": stats,
            "replacements": corrected_logs
        }
        with open(args.detail_output, "w", encoding="utf-8") as f:
            json.dump(detail_report, f, ensure_ascii=False, indent=2)
        print(f"\n📝 详细替换过程已保存到: {args.detail_output}（仅 {len(corrected_logs)} 条修正记录）")
    
    print(f"\n✅ 处理完成！输出文件: {args.output}")


if __name__ == "__main__":
    main()
