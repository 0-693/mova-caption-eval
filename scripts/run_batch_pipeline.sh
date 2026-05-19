#!/bin/bash
# 批量模型评测流水线（可插拔框架，支持多数据集）
# 默认对 single_speaker + multi_speaker 双数据集分别推理和评测
# 依赖：pip install aiohttp tqdm pyyaml pypinyin python-Levenshtein

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CONFIGS_DIR="$PROJECT_DIR/configs"
DATA_DIR="$PROJECT_DIR/new-data"

# ====== 数据集配置 ======
# 默认从 configs/datasets.yaml 读取；环境变量 DATASET_SELECT / DATA_FILES 可覆盖
DATASET_CONFIG="${DATASET_CONFIG:-$CONFIGS_DIR/datasets.yaml}"
if [ -z "$DATA_FILES" ] && [ -f "$DATASET_CONFIG" ]; then
    _resolved=$(python3 -c "
import yaml, os
cfg = yaml.safe_load(open('$DATASET_CONFIG')) or {}
data_dir = os.path.join('$PROJECT_DIR', cfg.get('data_dir', 'new-data'))
files = cfg.get('files')
if files:
    paths = [os.path.join(data_dir, f) if not os.path.isabs(f) else f for f in files]
    print(','.join(paths))
else:
    sel = os.environ.get('DATASET_SELECT') or cfg.get('select', 'both')
    if sel in ('single', 'single_speaker'):
        print(os.path.join(data_dir, 'single_speaker.jsonl'))
    elif sel in ('multi', 'multi_speaker'):
        print(os.path.join(data_dir, 'multi_speaker.jsonl'))
    else:
        print(os.path.join(data_dir, 'single_speaker.jsonl') + ',' + os.path.join(data_dir, 'multi_speaker.jsonl'))
" 2>/dev/null)
    [ -n "$_resolved" ] && DATA_FILES="$_resolved"
fi
if [ -z "$DATA_FILES" ]; then
    case "${DATASET_SELECT:-both}" in
        single|single_speaker) DATA_FILES="$DATA_DIR/single_speaker.jsonl" ;;
        multi|multi_speaker)   DATA_FILES="$DATA_DIR/multi_speaker.jsonl" ;;
        *)                     DATA_FILES="$DATA_DIR/single_speaker.jsonl,$DATA_DIR/multi_speaker.jsonl" ;;
    esac
fi
GT_JSONLS="${GT_JSONLS:-$DATA_FILES}"

# ====== 其他参数 ======
MODEL_LIST="${MODEL_LIST:-$PROJECT_DIR/model_list.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_DIR/eval-output/batch_$(date +%Y%m%d_%H%M%S)}"
METRICS_CONFIG="${METRICS_CONFIG:-$CONFIGS_DIR/default_metrics.yaml}"

CONCURRENCY="${CONCURRENCY:-16}"
FPS="${FPS:-6}"
MAX_TOKENS="${MAX_TOKENS:-2048}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-4}"
NUM_GPUS_PER_NODE="${NUM_GPUS_PER_NODE:-8}"
WORLD_SIZE="${WORLD_SIZE:-1}"
CLEANUP_WAIT="${CLEANUP_WAIT:-20}"

if [ "$1" == "-h" ] || [ "$1" == "--help" ]; then
    echo "omni-eval-pipeline - 可插拔评测框架（支持多数据集）"
    echo ""
    echo "用法: bash $0"
    echo ""
    echo "环境变量:"
    echo "  MODEL_LIST        模型列表 JSONL"
    echo "  DATASET_CONFIG    数据集配置 YAML (默认: configs/datasets.yaml)"
    echo "  DATASET_SELECT    数据集选择: single | multi | both（覆盖 yaml 中的 select）"
    echo "  DATA_FILES        数据文件（逗号分隔，若设置则覆盖配置文件）"
    echo "  GT_JSONLS         GT 文件（逗号分隔，与 DATA_FILES 一一对应；单个则复用）"
    echo "  OUTPUT_DIR        输出目录"
    echo "  METRICS_CONFIG    指标配置 YAML (默认: configs/default_metrics.yaml)"
    echo "  SKIP_INFERENCE    1=跳过推理，仅评测"
    echo "  EVAL_WORKERS      skip-inference 时并发评测任务数 (默认 4)"
    echo ""
    echo "  INF_API_KEY       评测 API 密钥"
    echo "  INF_API_BASE      评测 API 端点"
    echo "  INF_MODEL         评测模型"
    echo ""
    echo "  CONCURRENCY       推理并发数 (默认: 16)"
    echo "  FPS               视频 FPS (默认: 6)"
    echo "  MAX_TOKENS        最大生成 tokens (默认: 2048)"
    echo "  TENSOR_PARALLEL_SIZE  Tensor 并行 (默认: 4)"
    echo "  NUM_GPUS_PER_NODE 每节点 GPU 数 (默认: 8)"
    echo "  WORLD_SIZE        节点总数 (默认: 1)"
    echo "  CLEANUP_WAIT      模型卸载等待秒数 (默认: 20)"
    exit 0
fi

echo "====== omni-eval-pipeline ======"
echo "模型列表:   $MODEL_LIST"
echo "数据集配置: $DATASET_CONFIG"
echo "数据文件:   $DATA_FILES"
echo "GT 文件:    $GT_JSONLS"
echo "输出目录:   $OUTPUT_DIR"
echo "指标配置:   $METRICS_CONFIG"
echo "跳过推理:   ${SKIP_INFERENCE:-0}"
echo "API 密钥:   $([ -n "$INF_API_KEY" ] && echo "已设置 (${#INF_API_KEY} 字符)" || echo "使用默认")"
echo "API 端点:   ${INF_API_BASE:-多端点负载均衡}"
echo "================================"

[ ! -f "$MODEL_LIST" ] && { echo "模型列表不存在: $MODEL_LIST"; exit 1; }

# 检查所有数据文件
IFS=',' read -ra DF_ARR <<< "$DATA_FILES"
for f in "${DF_ARR[@]}"; do
    f=$(echo "$f" | xargs)
    [ ! -f "$f" ] && { echo "数据文件不存在: $f"; exit 1; }
done

IFS=',' read -ra GT_ARR <<< "$GT_JSONLS"
for f in "${GT_ARR[@]}"; do
    f=$(echo "$f" | xargs)
    [ ! -f "$f" ] && { echo "GT 文件不存在: $f"; exit 1; }
done

echo "检查 Python 依赖..."
python3 -c "import aiohttp, yaml" 2>/dev/null || {
    echo "缺少依赖: pip install aiohttp pyyaml"
    exit 1
}
python3 -c "import pypinyin" 2>/dev/null || echo "建议安装 pypinyin（cpPER 需要）"
python3 -c "import Levenshtein" 2>/dev/null || echo "建议安装 python-Levenshtein"
echo "依赖检查完成"

cd "$PROJECT_DIR"
export PYTHONPATH="$PROJECT_DIR:$PYTHONPATH"

PIPELINE_ARGS="--model-list $MODEL_LIST"
PIPELINE_ARGS="$PIPELINE_ARGS --data-files $DATA_FILES"
PIPELINE_ARGS="$PIPELINE_ARGS --gt-jsonls $GT_JSONLS"
PIPELINE_ARGS="$PIPELINE_ARGS --output-dir $OUTPUT_DIR"
[ -n "$METRICS_CONFIG" ] && [ -f "$METRICS_CONFIG" ] && PIPELINE_ARGS="$PIPELINE_ARGS --metrics-config $METRICS_CONFIG"
[ "$SKIP_INFERENCE" = "1" ] && PIPELINE_ARGS="$PIPELINE_ARGS --skip-inference"
EVAL_WORKERS="${EVAL_WORKERS:-4}"
[ "$SKIP_INFERENCE" = "1" ] && PIPELINE_ARGS="$PIPELINE_ARGS --eval-workers $EVAL_WORKERS"
PIPELINE_ARGS="$PIPELINE_ARGS --concurrency $CONCURRENCY --fps $FPS --max-tokens $MAX_TOKENS"
PIPELINE_ARGS="$PIPELINE_ARGS --tensor-parallel-size $TENSOR_PARALLEL_SIZE --num-gpus-per-node $NUM_GPUS_PER_NODE --world-size $WORLD_SIZE --cleanup-wait $CLEANUP_WAIT"

echo "启动流水线..."
python3 -m core.pipeline $PIPELINE_ARGS

echo ""
echo "====== 完成 ======"
echo "输出目录: $OUTPUT_DIR"
echo "汇总 CSV: $OUTPUT_DIR/final_summary_*.csv"
