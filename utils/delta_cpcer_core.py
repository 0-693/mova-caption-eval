"""
Delta cpCER (Delta Concatenated Permutation Character Error Rate) 核心实现
Delta cpCER = cpCER - CER

用于衡量说话人匹配优化的影响：
- Delta cpCER = 0: 说话人顺序完全正确
- Delta cpCER < 0: 通过最优匹配降低了错误率（说话人顺序有问题但被修正）
- Delta cpCER ≈ 0 且接近负数: 说话人顺序有轻微错误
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


# ==================== CER 计算（不考虑说话人匹配）====================

def calculate_standard_cer(pred_text: str, ref_text: str) -> dict:
    """
    计算标准 CER（去掉所有说话人标签，直接比较整个文本）。
    
    标准 CER 不考虑说话人信息，只评估文本内容的准确性。
    
    Args:
        pred_text: 预测文本（带说话人标签）
        ref_text: 参考文本（带说话人标签）
    
    Returns:
        dict: 包含 CER、字符数、错误数的字典
    """
    # 去掉所有说话人标签 [S1] [S2] 等
    pred_clean = re.sub(r'\[S\d+\]', '', pred_text)
    ref_clean = re.sub(r'\[S\d+\]', '', ref_text)
    
    # 标准化文本（去标点）
    pred_normalized = remove_punct(pred_clean)
    ref_normalized = remove_punct(ref_clean)
    
    # 计算 CER（作为单个字符串比较）
    cer_result = process_characters([ref_normalized], [pred_normalized])
    ref_chars = cer_result.hits + cer_result.substitutions + cer_result.deletions
    error_chars = cer_result.substitutions + cer_result.insertions + cer_result.deletions
    
    return {
        'cer': cer_result.cer * 100 if ref_chars > 0 else 0.0,
        'ref_chars': ref_chars,
        'error_chars': error_chars
    }


# ==================== cpCER 计算（考虑说话人最优匹配）====================

def calculate_cp_cer(pred_text: str, ref_text: str) -> dict:
    """
    计算 cpCER（使用最优说话人匹配）。
    
    Args:
        pred_text: 预测文本（带说话人标签）
        ref_text: 参考文本（带说话人标签）
    
    Returns:
        dict: 包含 cpCER、字符数、错误数、配对方案的字典
    """
    # 根据说话人标签划分出发言段（字典 key 为标签，value 为文本）
    pred_spk_text = split_by_speaker(pred_text)
    ref_spk_text = split_by_speaker(ref_text)

    # 删除标点符号
    pred_spk_text = {k: remove_punct(v) for k, v in pred_spk_text.items()}
    ref_spk_text = {k: remove_punct(v) for k, v in ref_spk_text.items()}

    # 计算最优说话人匹配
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

    # 根据配对方案重组文本
    ref_text_list = [
        ref_spk_text[k[0]] if k[0] else "" for k in assignment
    ]

    pred_text_list = [
        pred_spk_text[k[1]] if k[1] else "" for k in assignment
    ]

    # 计算字符错误率
    cer_result = process_characters(ref_text_list, pred_text_list)
    ref_chars = cer_result.hits + cer_result.substitutions + cer_result.deletions
    error_chars = cer_result.substitutions + cer_result.insertions + cer_result.deletions

    return {
        'cpcer': cer_result.cer * 100 if ref_chars > 0 else 0.0,
        'ref_chars': ref_chars,
        'error_chars': error_chars,
        'assignment': assignment
    }


# ==================== 主函数：Delta cpCER ====================

def delta_cp_cer(predictions, references, return_detailed=False):
    """
    计算 Delta cpCER = cpCER - CER
    
    Delta cpCER 衡量说话人匹配优化的影响：
    - Delta cpCER ≈ 0: 说话人顺序正确或内容一致（去标签后相同）
    - Delta cpCER < 0: 说话人标签错误，但通过最优匹配降低了错误率
    - Delta cpCER 的绝对值越大：说话人顺序错误对评估的影响越大
    
    重要说明：
    - 标准 CER: 去掉所有 [S1] [S2] 标签后，直接比较文本内容
    - cpCER: 先用匈牙利算法匹配说话人，再比较文本内容
    - 如果去标签后的文本完全相同，标准 CER = 0，Delta cpCER 也 ≈ 0
    
    处理流程：
    1. 计算标准 CER（去掉所有说话人标签，直接比较文本）
    2. 计算 cpCER（使用匈牙利算法最优匹配说话人后比较）
    3. 计算差值 Delta cpCER = cpCER - CER
    
    Args:
        predictions (list of str): 预测文本列表，每条文本包含说话人标签（如 "[S1]", "[S2]"）。
        references (list of str): 参考文本列表，每条文本包含说话人标签。
        return_detailed (bool): 是否返回详细信息，包括每个样本的 CER、cpCER 和 Delta。
        
    Returns:
        float or dict: 
            - 如果 return_detailed=False: Delta cpCER 的百分比表示（可为负数）。
            - 如果 return_detailed=True: 包含详细信息的字典，格式为：
                {
                    'overall_delta_cpcer': float,      # 总体 Delta cpCER
                    'overall_cer': float,               # 总体标准 CER
                    'overall_cpcer': float,             # 总体 cpCER
                    'sample_details': list,             # 每个样本的详细信息
                    'total_chars': int,                 # 总字符数
                    'num_samples': int                  # 样本数量
                }
                
    Example:
        # 例子1：说话人顺序反了，但内容完全一致
        predictions = [
            "[S2] 你好大家 [S1] 很高兴见到你"  # 说话人顺序反了
        ]
        references = [
            "[S1] 你好大家 [S2] 很高兴见到你"
        ]
        
        result = delta_cp_cer(predictions, references, return_detailed=True)
        # result['overall_cer'] = 0% (去标签后文本完全相同)
        # result['overall_cpcer'] = 0% (匹配后也相同)
        # result['overall_delta_cpcer'] = 0% (差值为0)
        
        # 例子2：说话人顺序反了，且内容有误
        predictions2 = [
            "[S2] 你好 [S1] 再见"  # S2说"你好"，S1说"再见"
        ]
        references2 = [
            "[S1] 你好 [S2] 再见"  # S1说"你好"，S2说"再见"
        ]
        # 去标签后：pred="你好再见", ref="你好再见" → CER = 0%
        # 最优匹配后：S1↔S2, S2↔S1 → cpCER = 0%
        # Delta cpCER = 0%
    """
    total_chars_cer = 0
    total_errors_cer = 0
    total_chars_cpcer = 0
    total_errors_cpcer = 0
    sample_details = []

    for idx, (pred_text, ref_text) in enumerate(zip(predictions, references)):
        # 1. 计算标准 CER（不匹配说话人）
        cer_result = calculate_standard_cer(pred_text, ref_text)
        
        # 2. 计算 cpCER（最优匹配说话人）
        cpcer_result = calculate_cp_cer(pred_text, ref_text)
        
        # 3. 计算 Delta cpCER
        delta = cpcer_result['cpcer'] - cer_result['cer']
        
        # 累加统计
        total_chars_cer += cer_result['ref_chars']
        total_errors_cer += cer_result['error_chars']
        total_chars_cpcer += cpcer_result['ref_chars']
        total_errors_cpcer += cpcer_result['error_chars']
        
        # 收集详细信息
        if return_detailed:
            sample_detail = {
                'sample_index': idx,
                'cer': cer_result['cer'],
                'cpcer': cpcer_result['cpcer'],
                'delta_cpcer': delta,
                'ref_chars': cer_result['ref_chars'],
                'cer_errors': cer_result['error_chars'],
                'cpcer_errors': cpcer_result['error_chars'],
                'assignment': cpcer_result['assignment'],
            }
            sample_details.append(sample_detail)

    # 计算总体指标
    overall_cer = 100 * total_errors_cer / total_chars_cer if total_chars_cer > 0 else 0
    overall_cpcer = 100 * total_errors_cpcer / total_chars_cpcer if total_chars_cpcer > 0 else 0
    overall_delta = overall_cpcer - overall_cer
    
    if return_detailed:
        return {
            'overall_delta_cpcer': overall_delta,
            'overall_cer': overall_cer,
            'overall_cpcer': overall_cpcer,
            'sample_details': sample_details,
            'total_chars': total_chars_cer,
            'num_samples': len(predictions)
        }
    else:
        return overall_delta


# ==================== 测试代码 ====================

if __name__ == "__main__":
    print("=" * 60)
    print("Delta cpCER 测试")
    print("=" * 60)
    
    # 测试1：说话人顺序正确
    print("\n测试1：说话人顺序正确，内容完全一致")
    predictions1 = ["[S1] 你好大家 [S2] 很高兴见到你"]
    references1 = ["[S1] 你好大家 [S2] 很高兴见到你"]
    
    result1 = delta_cp_cer(predictions1, references1, return_detailed=True)
    print(f"  标准 CER (去标签后比较): {result1['overall_cer']:.2f}%")
    print(f"  cpCER (最优匹配后比较): {result1['overall_cpcer']:.2f}%")
    print(f"  Delta cpCER: {result1['overall_delta_cpcer']:.2f}%")
    print(f"  解释: Delta = 0 表示说话人顺序正确，内容也正确")
    
    # 测试2：说话人顺序错误，但内容完全一致
    print("\n测试2：说话人顺序完全反转，但内容完全一致")
    predictions2 = ["[S2] 你好大家 [S1] 很高兴见到你"]
    references2 = ["[S1] 你好大家 [S2] 很高兴见到你"]
    
    result2 = delta_cp_cer(predictions2, references2, return_detailed=True)
    print(f"  标准 CER (去标签后比较): {result2['overall_cer']:.2f}%")
    print(f"  cpCER (最优匹配后比较): {result2['overall_cpcer']:.2f}%")
    print(f"  Delta cpCER: {result2['overall_delta_cpcer']:.2f}%")
    print(f"  解释: 标准 CER = 0（内容一致），cpCER = 0（匹配后一致），Delta = 0")
    print(f"  说明: 去掉标签后内容完全相同，所以标准 CER 也是 0")
    
    # 测试3：说话人顺序错误且内容有误
    print("\n测试3：说话人顺序错误且内容有误差")
    predictions3 = ["[S2] 你好大家 [S1] 很高兴见到你们"]
    references3 = ["[S1] 你好大家 [S2] 很高兴见到你"]
    
    result3 = delta_cp_cer(predictions3, references3, return_detailed=True)
    print(f"  标准 CER (去标签后比较): {result3['overall_cer']:.2f}%")
    print(f"  cpCER (最优匹配后比较): {result3['overall_cpcer']:.2f}%")
    print(f"  Delta cpCER: {result3['overall_delta_cpcer']:.2f}%")
    print(f"  说话人配对: {result3['sample_details'][0]['assignment']}")
    print(f"  解释: 内容有差异（'你们' vs '你'），标准 CER 和 cpCER 都会检测到")
    
    # 测试4：说话人顺序正确，但内容有误
    print("\n测试4：说话人顺序正确，但内容有误")
    predictions4 = ["[S1] 你好大家 [S2] 很高兴见到你们"]
    references4 = ["[S1] 你好大家 [S2] 很高兴见到你"]
    
    result4 = delta_cp_cer(predictions4, references4, return_detailed=True)
    print(f"  标准 CER (去标签后比较): {result4['overall_cer']:.2f}%")
    print(f"  cpCER (最优匹配后比较): {result4['overall_cpcer']:.2f}%")
    print(f"  Delta cpCER: {result4['overall_delta_cpcer']:.2f}%")
    print(f"  解释: Delta = 0，因为说话人顺序正确，两种方法结果相同")
    
    # 详细信息
    print("\n" + "=" * 60)
    print("详细统计（测试3）:")
    for detail in result3['sample_details']:
        print(f"\n样本 {detail['sample_index']}:")
        print(f"  标准 CER: {detail['cer']:.2f}%")
        print(f"  cpCER: {detail['cpcer']:.2f}%")
        print(f"  Delta cpCER: {detail['delta_cpcer']:.2f}%")
        print(f"  参考字符数: {detail['ref_chars']}")
        print(f"  标准 CER 错误数: {detail['cer_errors']:.2f}")
        print(f"  cpCER 错误数: {detail['cpcer_errors']:.2f}")
        print(f"  说话人配对: {detail['assignment']}")
