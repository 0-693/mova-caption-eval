"""
cpCER (Concatenated Permutation Character Error Rate) 核心实现
用于计算多说话人转录的字符错误率，通过最优说话人匹配来处理说话人标签不一致的问题。
"""

import re
import itertools
import logging
from collections import defaultdict
from typing import Callable

from jiwer import process_characters

logger = logging.getLogger(__name__)

# ==================== 工具函数 ====================

SPACE_LIST = [' ', '\t', '\r', '\n']
PUNCTS = [
    '!', ',', '?', '、', '。', '！', '，', '；', '？', '：', '「', '」', '︰', '『', '』',
    '《', '》', '.', '-', '|', '(', ')', '[', ']', '{', '}', '"', "'", '…', '·', '—', '～',
    '【', '】', '〔', '〕', '〈', '〉', '﹃', '﹄', '﹁', '﹂', ''', ''', '"', '"',
]


def remove_punct(text: str) -> str:
    """
    移除标点符号并转换为小写。
    
    Args:
        text (str): 输入文本
        
    Returns:
        str: 移除标点后的小写文本
    """
    for p in SPACE_LIST + PUNCTS:
        text = text.replace(p, '')
    text = text.lower()
    return text


def distance_fn(x, y):
    """
    计算两个字符串之间的编辑距离（字符级）。
    
    Args:
        x (str): 第一个字符串
        y (str): 第二个字符串
        
    Returns:
        int: 编辑距离（替换数 + 插入数 + 删除数）
    """
    result = process_characters(x, y)
    return result.substitutions + result.insertions + result.deletions


# ==================== 说话人匹配算法 ====================

def _minimum_permutation_assignment(
        reference: dict[str, str],
        hypothesis: dict[str, str],
        distance_fn: Callable[[str, str], int] = distance_fn,
        missing: str = ""
) -> tuple:
    """
    使用匈牙利算法计算参考说话人和预测说话人之间的最优匹配。
    
    通过计算所有可能的说话人配对的距离矩阵，找到总距离最小的配对方案。
    支持说话人数量不一致的情况（通过填充空字符串）。

    Args:
        reference (dict[str, str]): 参考说话人字典，key为说话人标签，value为文本
        hypothesis (dict[str, str]): 预测说话人字典，key为说话人标签，value为文本
        distance_fn (Callable): 计算两个文本距离的函数
        missing (str): 用于填充缺失说话人的默认值

    Returns:
        tuple: 包含三个元素
            - assignment: 最优配对方案，格式为 ((ref_spk, hyp_spk), ...)
            - distance: 总距离（int）
            - cost_matrix: 代价矩阵（numpy array）

    Example:
        >>> ref = {"S1": "你好", "S2": "再见"}
        >>> hyp = {"S1": "您好", "S2": "拜拜"}
        >>> assignment, distance, matrix = _minimum_permutation_assignment(ref, hyp)
    """
    import scipy.optimize
    import numpy as np

    # 构建代价矩阵：cost_matrix[i][j] 表示 ref_i 和 hyp_j 之间的距离
    cost_matrix = np.array([
        [
            distance_fn(tt, et)
            for et, _ in itertools.zip_longest(
                hypothesis.values(),
                reference.values(),  # 用于填充（处理预测说话人少于参考的情况）
                fillvalue=missing,
            )
        ]
        for tt, _ in itertools.zip_longest(
            reference.values(),
            hypothesis.values(),  # 用于填充（处理参考说话人少于预测的情况）
            fillvalue=missing,
        )
    ])

    # 如果矩阵为空，直接返回
    if cost_matrix.size == 0:
        return (), 0, cost_matrix

    # 使用匈牙利算法找到最优配对
    row_ind, col_ind = scipy.optimize.linear_sum_assignment(cost_matrix)
    distances = cost_matrix[row_ind, col_ind]
    distances = list(distances)

    # 计算总距离
    distance = sum(distances)

    # 构建配对关系
    reference_keys = dict(enumerate(reference.keys()))
    hypothesis_keys = dict(enumerate(hypothesis.keys()))

    assignment = tuple([
        (reference_keys.get(r), hypothesis_keys.get(c))
        for r, c in itertools.zip_longest(row_ind, col_ind)
    ])
    
    return assignment, int(distance), cost_matrix


# ==================== 说话人分割 ====================

def split_by_speaker(text):
    """
    按说话人标签分割文本，将每个说话人的发言提取出来。
    
    使用正则表达式查找类似 "[S1]" 的标签，然后将对应文本（直到下一个说话人标签）归为该说话人。
    如果同一说话人出现多次，则将文本连接起来。
    
    Args:
        text (str): 带有说话人标签的完整转录文本。
        
    Returns:
        dict: 键为说话人标签（如 "[S1]"），值为该说话人的所有发言文本（已去除标签）。
        
    Example:
        Input: "[S1] 你好，大家 [S2] 很高兴见到你 [S1] 我也是"
        Output: {
            "[S1]": "你好，大家我也是",
            "[S2]": "很高兴见到你"
        }
    """
    # 找到所有说话人标签的位置
    speaker_positions = []
    for match in re.finditer(r'\[S\d+\]', text):
        speaker_positions.append((match.start(), match.end(), match.group()))
    
    if not speaker_positions:
        return {}
    
    speaker_text = defaultdict(str)
    
    for i, (start, end, speaker) in enumerate(speaker_positions):
        # 确定当前说话人片段的结束位置（下一个说话人标签的开始位置）
        if i < len(speaker_positions) - 1:
            next_start = speaker_positions[i + 1][0]
            content = text[end:next_start]
        else:
            # 最后一个说话人，取到文本末尾
            content = text[end:]
        
        speaker_text[speaker] += content.strip()
    
    return dict(speaker_text)


# ==================== 主函数：cpCER ====================

def cp_cer(predictions, references, return_detailed=False):
    """
    计算 cpCER (Concatenated Permutation Character Error Rate)
    
    对于多说话人的转录，允许预测中说话人数量与参考中不一致（通过填充空字符串解决）。
    对预测说话人与参考说话人进行最优匹配（使用匈牙利算法），取拼接后 CER 最小的匹配方案。
    
    处理流程：
    1. 按说话人标签（如 [S1], [S2]）分割文本
    2. 移除标点符号
    3. 使用匈牙利算法找到最优说话人匹配
    4. 计算匹配后的字符错误率
    5. 累加所有样本的错误
    
    Args:
        predictions (list of str): 预测文本列表，每条文本包含说话人标签（如 "[S1]", "[S2]"）。
        references (list of str): 参考文本列表，每条文本包含说话人标签。
        return_detailed (bool): 是否返回详细的 CER 信息，包括每个样本的错误率。
        
    Returns:
        float or dict: 
            - 如果 return_detailed=False: cpCER 的百分比表示（乘以 100）。
            - 如果 return_detailed=True: 包含详细信息的字典，格式为：
                {
                    'overall_cer': float,           # 总体 cpCER
                    'sample_details': list,         # 每个样本的详细信息
                    'total_chars': int,             # 总字符数
                    'total_errors': float,          # 总错误数
                    'num_samples': int              # 样本数量
                }
                
    Example:
        predictions = [
            "[S1] 你好大家 [S2] 很高兴见到你们",
            "[S2] 今天天气不错 [S1] 是的"
        ]
        references = [
            "[S1] 你好大家 [S2] 很高兴见到你",
            "[S1] 今天天气不错 [S2] 是的"
        ]
        
        # 简单模式
        score = cp_cer(predictions, references)
        print(f"cpCER: {score:.2f}%")
        
        # 详细模式
        result = cp_cer(predictions, references, return_detailed=True)
        print(f"总体 cpCER: {result['overall_cer']:.2f}%")
    """
    total_chars = 0   # 所有样本参考文本的字符总数
    total_errors = 0  # 加权累计的错误字符数
    sample_details = []  # 存储每个样本的详细信息

    for idx, (pred_text, ref_text) in enumerate(zip(predictions, references)):
        # 1. 根据说话人标签划分出发言段（字典 key 为标签，value 为文本）
        pred_spk_text = split_by_speaker(pred_text)
        ref_spk_text = split_by_speaker(ref_text)

        # 2. 删除标点符号
        pred_spk_text = {k: remove_punct(v) for k, v in pred_spk_text.items()}
        ref_spk_text = {k: remove_punct(v) for k, v in ref_spk_text.items()}

        # 3. 计算最优说话人匹配
        max_spk_num = max(len(pred_spk_text), len(ref_spk_text))
        if max_spk_num > 100:
            # 说话人过多时，使用默认配对（不进行优化）
            logger.warning(f"说话人数量过多 ({max_spk_num})，使用默认配对方案")
            assignment = [
                (spk1, spk2) for spk1, spk2 in itertools.zip_longest(
                    ref_spk_text.keys(),
                    pred_spk_text.keys(),
                    fillvalue=None
                )
            ]
        else:
            # 使用匈牙利算法找到最优配对
            assignment, distance, score_matrix = _minimum_permutation_assignment(
                ref_spk_text,
                pred_spk_text,
                distance_fn=distance_fn
            )

        # 4. 根据配对方案重组文本
        ref_text_list = [
            ref_spk_text[k[0]] if k[0] else "" for k in assignment
        ]

        pred_text_list = [
            pred_spk_text[k[1]] if k[1] else "" for k in assignment
        ]

        # 5. 计算字符错误率
        cer_result = process_characters(ref_text_list, pred_text_list)
        sample_cer = cer_result.cer
        # 注意：由于 jiwer 的实现方式，这里的 deletions 实际对应 insertions
        sample_ref_chars = cer_result.hits + cer_result.substitutions + cer_result.deletions
        sample_error_chars = cer_result.substitutions + cer_result.insertions + cer_result.deletions

        # 6. 收集详细信息
        if return_detailed:
            sample_detail = {
                'sample_index': idx,
                'best_cer': sample_cer * 100,  # 转换为百分比
                'ref_chars': sample_ref_chars,
                'error_chars': sample_error_chars,
                'assignment': assignment,
            }
            sample_details.append(sample_detail)

        # 7. 累加到总体统计
        total_chars += sample_ref_chars
        total_errors += sample_error_chars

    # 8. 计算最终的 cpCER
    final_cp_cer = 100 * total_errors / total_chars if total_chars > 0 else 0
    
    if return_detailed:
        return {
            'overall_cer': final_cp_cer,
            'sample_details': sample_details,
            'total_chars': total_chars,
            'total_errors': total_errors,
            'num_samples': len(predictions)
        }
    else:
        return final_cp_cer


# ==================== 测试代码 ====================

if __name__ == "__main__":
    # 测试示例
    predictions = [
        "[S2]啊您就刚刚说到这个超高频交易，就是Ultra-[S1]对。 [S2]... high frequency。"
    ]
    references = [
        "[S2]啊，您这刚刚说到这个超高频交易，就是ultra [S1]对 [S2]high frequency."
    ]
    
    # 简单模式
    cer_score = cp_cer(predictions, references)
    print(f"cpCER Score: {cer_score:.2f}%")
    
    # 详细模式
    detailed_result = cp_cer(predictions, references, return_detailed=True)
    if isinstance(detailed_result, dict):
        print(f"\n详细结果:")
        print(f"总体 cpCER: {detailed_result['overall_cer']:.2f}%")
        print(f"总字符数: {detailed_result['total_chars']}")
        print(f"总错误数: {detailed_result['total_errors']:.2f}")
        print(f"样本数量: {detailed_result['num_samples']}")
        
        for detail in detailed_result['sample_details']:
            print(f"\n样本 {detail['sample_index']}:")
            print(f"  最优 CER: {detail['best_cer']:.2f}%")
            print(f"  参考字符数: {detail['ref_chars']}")
            print(f"  错误字符数: {detail['error_chars']:.2f}")
            print(f"  说话人配对: {detail['assignment']}")
