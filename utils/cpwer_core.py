"""
cpWER (Concatenated Permutation Word Error Rate) 核心实现
用于计算多说话人英文转录的词错误率，通过最优说话人匹配来处理说话人标签不一致的问题。

注意：此实现针对英文文本，使用空格作为词边界进行分词。
"""

import re
import itertools
import logging
from collections import defaultdict
from typing import Callable

from jiwer import process_words

logger = logging.getLogger(__name__)

# ==================== 工具函数 ====================

# 英文标点符号列表（用于移除）
ENGLISH_PUNCTS = [
    '!', ',', '?', '.', ';', ':', '-', '|', '(', ')', '[', ']', '{', '}', 
    '"', "'", '…', '—', '–', '/', '\\', '*', '&', '%', '$', '#', '@', 
    '~', '`', '^', '<', '>', '=', '+', '_'
]


def remove_punct_for_words(text: str) -> str:
    """
    移除英文标点符号并转换为小写，但保留空格用于分词。
    
    此函数专门针对英文文本设计，通过空格进行词分割。
    
    Args:
        text (str): 输入英文文本
        
    Returns:
        str: 移除标点后的小写文本（保留空格用于分词）
        
    Example:
        Input: "Hello, world! How are you?"
        Output: "hello world how are you"
    """
    # 移除标点符号，但保留空格
    for p in ENGLISH_PUNCTS:
        text = text.replace(p, ' ')
    # 规范化空格：将多个连续空格替换为单个空格
    text = re.sub(r'\s+', ' ', text)
    text = text.lower().strip()
    return text


def distance_fn_words(x, y):
    """
    计算两个英文字符串之间的编辑距离（词级）。
    
    使用空格作为词边界进行分词，然后计算词级别的编辑距离。
    
    Args:
        x (str): 第一个英文字符串
        y (str): 第二个英文字符串
        
    Returns:
        int: 编辑距离（替换数 + 插入数 + 删除数）
    """
    result = process_words(x, y)
    return result.substitutions + result.insertions + result.deletions


# ==================== 说话人匹配算法 ====================

def _minimum_permutation_assignment(
        reference: dict[str, str],
        hypothesis: dict[str, str],
        distance_fn: Callable[[str, str], int] = distance_fn_words,
        missing: str = ""
) -> tuple:
    """
    使用匈牙利算法计算参考说话人和预测说话人之间的最优匹配。
    
    通过计算所有可能的说话人配对的距离矩阵，找到总距离最小的配对方案。
    支持说话人数量不一致的情况（通过填充空字符串）。
    
    此函数使用词级距离函数（针对英文），但也可用于其他距离函数。

    Args:
        reference (dict[str, str]): 参考说话人字典，key为说话人标签，value为文本
        hypothesis (dict[str, str]): 预测说话人字典，key为说话人标签，value为文本
        distance_fn (Callable): 计算两个文本距离的函数（默认使用词级距离）
        missing (str): 用于填充缺失说话人的默认值

    Returns:
        tuple: 包含三个元素
            - assignment: 最优配对方案，格式为 ((ref_spk, hyp_spk), ...)
            - distance: 总距离（int）
            - cost_matrix: 代价矩阵（numpy array）

    Example:
        >>> ref = {"[S1]": "hello world", "[S2]": "goodbye friend"}
        >>> hyp = {"[S1]": "hello world", "[S2]": "bye friend"}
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
    
    适用于英文和中文等多语言文本。
    
    Args:
        text (str): 带有说话人标签的完整转录文本。
        
    Returns:
        dict: 键为说话人标签（如 "[S1]"），值为该说话人的所有发言文本（已去除标签）。
        
    Example:
        Input: "[S1] Hello, everyone [S2] Nice to meet you [S1] Me too"
        Output: {
            "[S1]": "Hello, everyone Me too",
            "[S2]": "Nice to meet you"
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


# ==================== 主函数：cpWER ====================

def cp_wer(predictions, references, return_detailed=False):
    """
    计算 cpWER (Concatenated Permutation Word Error Rate)
    
    针对英文多说话人转录的词错误率计算。允许预测中说话人数量与参考中不一致（通过填充空字符串解决）。
    对预测说话人与参考说话人进行最优匹配（使用匈牙利算法），取拼接后 WER 最小的匹配方案。
    
    注意：此函数针对英文文本设计，使用空格作为词边界进行分词。
    
    处理流程：
    1. 按说话人标签（如 [S1], [S2]）分割文本
    2. 移除英文标点符号（保留空格用于分词）
    3. 使用匈牙利算法找到最优说话人匹配
    4. 计算匹配后的词错误率（基于空格分词）
    5. 累加所有样本的错误
    
    Args:
        predictions (list of str): 预测英文文本列表，每条文本包含说话人标签（如 "[S1]", "[S2]"）。
        references (list of str): 参考英文文本列表，每条文本包含说话人标签。
        return_detailed (bool): 是否返回详细的 WER 信息，包括每个样本的错误率。
        
    Returns:
        float or dict: 
            - 如果 return_detailed=False: cpWER 的百分比表示（乘以 100）。
            - 如果 return_detailed=True: 包含详细信息的字典，格式为：
                {
                    'overall_wer': float,           # 总体 cpWER
                    'sample_details': list,         # 每个样本的详细信息
                    'total_words': int,             # 总词数
                    'total_errors': float,          # 总错误数
                    'num_samples': int              # 样本数量
                }
                
    Example:
        predictions = [
            "[S1] Hello everyone [S2] Nice to meet you all",
            "[S2] The weather is nice today [S1] Yes it is"
        ]
        references = [
            "[S1] Hello everyone [S2] Nice to meet you",
            "[S1] The weather is nice today [S2] Yes it is"
        ]
        
        # 简单模式
        score = cp_wer(predictions, references)
        print(f"cpWER: {score:.2f}%")
        
        # 详细模式
        result = cp_wer(predictions, references, return_detailed=True)
        print(f"Overall cpWER: {result['overall_wer']:.2f}%")
    """
    total_words = 0   # 所有样本参考文本的词总数
    total_errors = 0  # 加权累计的错误词数
    sample_details = []  # 存储每个样本的详细信息

    for idx, (pred_text, ref_text) in enumerate(zip(predictions, references)):
        # 1. 根据说话人标签划分出发言段（字典 key 为标签，value 为文本）
        pred_spk_text = split_by_speaker(pred_text)
        ref_spk_text = split_by_speaker(ref_text)

        # 2. 删除标点符号（保留空格用于分词）
        pred_spk_text = {k: remove_punct_for_words(v) for k, v in pred_spk_text.items()}
        ref_spk_text = {k: remove_punct_for_words(v) for k, v in ref_spk_text.items()}

        # 3. 计算最优说话人匹配
        max_spk_num = max(len(pred_spk_text), len(ref_spk_text))
        if max_spk_num > 100:
            # 说话人过多时，使用默认配对（不进行优化）
            logger.warning(f"Too many speakers ({max_spk_num}), using default assignment")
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
                distance_fn=distance_fn_words
            )

        # 4. 根据配对方案重组文本
        ref_text_list = [
            ref_spk_text[k[0]] if k[0] else "" for k in assignment
        ]

        pred_text_list = [
            pred_spk_text[k[1]] if k[1] else "" for k in assignment
        ]

        # 5. 计算词错误率
        wer_result = process_words(ref_text_list, pred_text_list)
        sample_wer = wer_result.wer
        # 注意：由于 jiwer 的实现方式，这里的 deletions 实际对应 insertions
        sample_ref_words = wer_result.hits + wer_result.substitutions + wer_result.deletions
        sample_error_words = wer_result.substitutions + wer_result.insertions + wer_result.deletions

        # 6. 收集详细信息
        if return_detailed:
            sample_detail = {
                'sample_index': idx,
                'best_wer': sample_wer * 100,  # 转换为百分比
                'ref_words': sample_ref_words,
                'error_words': sample_error_words,
                'assignment': assignment,
            }
            sample_details.append(sample_detail)

        # 7. 累加到总体统计
        total_words += sample_ref_words
        total_errors += sample_error_words

    # 8. 计算最终的 cpWER
    final_cp_wer = 100 * total_errors / total_words if total_words > 0 else 0
    
    if return_detailed:
        return {
            'overall_wer': final_cp_wer,
            'sample_details': sample_details,
            'total_words': total_words,
            'total_errors': total_errors,
            'num_samples': len(predictions)
        }
    else:
        return final_cp_wer


# ==================== 测试代码 ====================

if __name__ == "__main__":
    # 测试示例（英文）
    predictions = [
        "[S1] Hello everyone [S2] Nice to meet you all [S1] Me too",
        "[S2] The weather is nice today [S1] Yes it is"
    ]
    references = [
        "[S1] Hello everyone [S2] Nice to meet you [S1] Me too",
        "[S1] The weather is nice today [S2] Yes it is"
    ]
    
    # 简单模式
    wer_score = cp_wer(predictions, references)
    print(f"cpWER Score: {wer_score:.2f}%")
    
    # 详细模式
    detailed_result = cp_wer(predictions, references, return_detailed=True)
    if isinstance(detailed_result, dict):
        print(f"\nDetailed Results:")
        print(f"Overall cpWER: {detailed_result['overall_wer']:.2f}%")
        print(f"Total words: {detailed_result['total_words']}")
        print(f"Total errors: {detailed_result['total_errors']:.2f}")
        print(f"Number of samples: {detailed_result['num_samples']}")
        
        for detail in detailed_result['sample_details']:
            print(f"\nSample {detail['sample_index']}:")
            print(f"  Best WER: {detail['best_wer']:.2f}%")
            print(f"  Reference words: {detail['ref_words']}")
            print(f"  Error words: {detail['error_words']:.2f}")
            print(f"  Speaker assignment: {detail['assignment']}")
