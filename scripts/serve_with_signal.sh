#!/bin/bash
# 带信号文件检测的推理脚本（一键启动版本）
# 在主节点运行，自动启动所有工作节点
# 工作节点会定期检查终止信号文件，主节点推理完成后创建信号文件

# 允许通过环境变量覆盖模型与展示名称，未设置时回落到默认模型
DEFAULT_MODEL="/inspire/ssd/project/video-generation/public/zhuying/rl-new/output/zy_omni_rl_general+nli_caption_reward_greedy_20260108_175901/checkpoint-570"
MODEL="${MODEL:-$DEFAULT_MODEL}"
MODEL_NAME="${MODEL_NAME:-$MODEL}"

# ==== 自动检测和启动配置 ====

# 1. 检测工作节点列表
if [ -z "$WORKER_HOSTS" ]; then
  if [ -f "$(dirname "$0")/../../.nodes" ]; then
    # 从 .nodes 文件读取（第一行是主节点，其他是工作节点）
    ALL_NODES=($(grep -v '^#' "$(dirname "$0")/../../.nodes" | grep -v '^[[:space:]]*$'))
    WORKER_HOSTS="${ALL_NODES[@]:1}"
  elif [ -f "$HOME/.nodes" ]; then
    ALL_NODES=($(grep -v '^#' "$HOME/.nodes" | grep -v '^[[:space:]]*$'))
    WORKER_HOSTS="${ALL_NODES[@]:1}"
  fi
fi

# 处理逗号分隔的节点列表（转换为空格分隔）
WORKER_HOSTS=$(echo "$WORKER_HOSTS" | tr ',' ' ')

# 2. 自动计算 WORLD_SIZE
if [ -z "$WORLD_SIZE" ]; then
  if [ -n "$WORKER_HOSTS" ]; then
    WORKER_COUNT=$(echo $WORKER_HOSTS | wc -w)
    export WORLD_SIZE=$((WORKER_COUNT + 1))
  else
    export WORLD_SIZE=1
  fi
fi

# 分布式环境变量
export MASTER_ADDR=${MASTER_ADDR:-"localhost"}
export MASTER_PORT=${MASTER_PORT:-29500}
export NODE_RANK=${RANK:-0}

# ==== 在主节点上自动启动工作节点 ====
if [ $NODE_RANK -eq 0 ] && [ -n "$WORKER_HOSTS" ] && [ "$AUTO_START_WORKERS" != "0" ]; then
  echo "====== 自动启动工作节点 ======"
  echo "工作节点: $WORKER_HOSTS"
  
  RANK=1
  for host in $WORKER_HOSTS; do
    echo "在节点 $host (rank $RANK) 启动服务..."
    
    # 构建启动命令
    ssh -o StrictHostKeyChecking=no "$host" "cd $(pwd) && \
      export MASTER_ADDR=$MASTER_ADDR && \
      export MASTER_PORT=$MASTER_PORT && \
      export NODE_RANK=$RANK && \
      export WORLD_SIZE=$WORLD_SIZE && \
      export MODEL=\"$MODEL\" && \
      export MODEL_NAME=\"$MODEL_NAME\" && \
      export NUM_GPUS_PER_NODE=${NUM_GPUS_PER_NODE:-8} && \
      export TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE:-4} && \
      export AUTO_START_WORKERS=0 && \
      nohup bash scripts/serve_with_signal.sh > logs/node_${RANK}.log 2>&1 &" &
    
    RANK=$((RANK + 1))
    sleep 2
  done
  
  echo "等待工作节点启动..."
  sleep 5
  echo "✓ 所有工作节点已启动"
  echo "=============================="
  echo ""
fi

# VLLM 服务配置
HOST_IP=$(python3 -c "import socket; s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(('8.8.8.8', 80)); ip = s.getsockname()[0]; s.close(); print(ip)")

# 自动推导配置
WORLD_SIZE=${WORLD_SIZE:-1}
NUM_GPUS_PER_NODE=${NUM_GPUS_PER_NODE:-8}
NUM_MACHINES=${WORLD_SIZE}
TOTAL_GPUS=$((NUM_MACHINES * NUM_GPUS_PER_NODE))

TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE:-4}
DATA_PARALLEL_SIZE=$((TOTAL_GPUS / TENSOR_PARALLEL_SIZE))
DATA_PARALLEL_SIZE_LOCAL=$((NUM_GPUS_PER_NODE / TENSOR_PARALLEL_SIZE))
DATA_PARALLEL_START_RANK=$((NODE_RANK * DATA_PARALLEL_SIZE_LOCAL))

if [ $NODE_RANK -eq 0 ]; then
  MASTER_IP=$HOST_IP
else
  # 尝试解析主机名，如果失败则使用 MASTER_ADDR 本身（可能已经是IP）
  MASTER_IP=$(python3 -c "
import socket
try:
    print(socket.gethostbyname('$MASTER_ADDR'))
except socket.gaierror:
    # 无法解析，尝试直接使用或查找环境变量
    import os
    master_ip = os.environ.get('MASTER_IP', '$MASTER_ADDR')
    print(master_ip)
" 2>/dev/null)
  
  # 如果还是空，尝试从环境变量获取
  if [ -z "$MASTER_IP" ]; then
    MASTER_IP=${MASTER_IP:-$MASTER_ADDR}
    echo "警告: 无法解析 MASTER_ADDR，使用: $MASTER_IP"
  fi
fi

# ==== 信号文件机制 ====
# 使用共享存储路径作为信号目录
SCRIPT_DIR_SIG="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIGNAL_DIR="${SIGNAL_DIR:-"$SCRIPT_DIR_SIG/../.signals"}"
SIGNAL_FILE="$SIGNAL_DIR/stop_signal_$$"

# 清理旧信号文件和目录
if [ $NODE_RANK -eq 0 ]; then
  # 清理所有旧的信号文件
  rm -rf "$SIGNAL_DIR" 2>/dev/null
  mkdir -p "$SIGNAL_DIR"
  echo "已清理信号目录: $SIGNAL_DIR"
fi

# 等待主节点创建信号目录
sleep 1

# 后台监控函数（工作节点使用）
monitor_stop_signal() {
  while true; do
    if [ -f "$SIGNAL_FILE" ]; then
      echo ""
      echo "[Node $NODE_RANK] 检测到终止信号文件，准备退出..."
      echo "[Node $NODE_RANK] 正在终止 vLLM 服务 (PID: $VLLM_PID)..."
      if [ -n "$VLLM_PID" ]; then
        kill $VLLM_PID 2>/dev/null
        sleep 3
        kill -9 $VLLM_PID 2>/dev/null
      fi
      echo "[Node $NODE_RANK] 等待资源清理..."
      sleep 5  # 等待ZMQ端口释放
      echo "[Node $NODE_RANK] ✓ vLLM 服务已终止"
      exit 0
    fi
    sleep 2  # 每2秒检查一次
  done
}

# 输出环境配置
echo "====== 环境配置 ======"
echo "MODEL: $MODEL"
echo "HOST_IP: $HOST_IP"
echo "MASTER_ADDR: $MASTER_ADDR"
echo "MASTER_PORT: $MASTER_PORT"
echo "NODE_RANK: $NODE_RANK"
echo "WORLD_SIZE: $WORLD_SIZE"
echo "NUM_GPUS_PER_NODE: $NUM_GPUS_PER_NODE"
echo "NUM_MACHINES: $NUM_MACHINES"
echo "TOTAL_GPUS: $TOTAL_GPUS"
echo "TENSOR_PARALLEL_SIZE: $TENSOR_PARALLEL_SIZE"
echo "DATA_PARALLEL_SIZE: $DATA_PARALLEL_SIZE"
echo "DATA_PARALLEL_SIZE_LOCAL: $DATA_PARALLEL_SIZE_LOCAL"
echo "DATA_PARALLEL_START_RANK: $DATA_PARALLEL_START_RANK"
echo "MASTER_IP: $MASTER_IP"
echo "SIGNAL_FILE: $SIGNAL_FILE"
echo "====================="

# 后台启动 vllm 服务
if [ $NODE_RANK -eq 0 ]; then
  vllm serve $MODEL --tensor-parallel-size $TENSOR_PARALLEL_SIZE \
                    --data-parallel-size $DATA_PARALLEL_SIZE \
                    --data-parallel-size-local $DATA_PARALLEL_SIZE_LOCAL \
                    --data-parallel-start-rank $DATA_PARALLEL_START_RANK \
                    --data-parallel-address $MASTER_IP \
                    --data-parallel-rpc-port 13345 \
                    --max-model-len 32768 \
                    --allowed-local-media-path / &
  VLLM_PID=$!
  echo "vLLM 服务 PID: $VLLM_PID"
else
  vllm serve $MODEL --tensor-parallel-size $TENSOR_PARALLEL_SIZE \
                    --data-parallel-size $DATA_PARALLEL_SIZE \
                    --data-parallel-size-local $DATA_PARALLEL_SIZE_LOCAL \
                    --data-parallel-start-rank $DATA_PARALLEL_START_RANK \
                    --data-parallel-address $MASTER_IP \
                    --data-parallel-rpc-port 13345 \
                    --max-model-len 32768 \
                    --headless \
                    --allowed-local-media-path / &
  VLLM_PID=$!
  echo "vLLM 服务 PID: $VLLM_PID"
  
  # 工作节点：启动后台监控进程
  echo "[Node $NODE_RANK] 启动信号监控..."
  monitor_stop_signal &
  MONITOR_PID=$!
fi

# 等待服务启动并进行健康检查（仅在 rank 0 执行）
if [ $NODE_RANK -eq 0 ]; then
  echo "等待服务启动..."
  sleep 10
  echo "执行健康检查..."
  python3 $(dirname "$0")/../core/health_check.py --address $HOST_IP --port 8000
  if [ $? -eq 0 ]; then
    echo "服务启动成功！"
    
    # 设置数据文件和模型路径
    DATA_FILE="${DATA_FILE:-"/inspire/ssd/project/video-generation/public/luoyinze/omni-eval-multinode/eval-pipeline/eval-data/testdata.jsonl"}"
    MODEL_NAME="${MODEL_NAME:-$MODEL}"
    CONCURRENCY=${CONCURRENCY:-16}
    FPS=${FPS:-6}
    MAX_TOKENS=${MAX_TOKENS:-2048}
    
    # 生成输出文件名
    TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
    DATA_BASENAME=$(basename "$DATA_FILE" .jsonl)
    OUTPUT_FILE="${OUTPUT_FILE:-"$(dirname "$0")/../inference_results/${DATA_BASENAME}_inference_${TIMESTAMP}.jsonl"}"
    mkdir -p "$(dirname "$OUTPUT_FILE")"
    
    # 开始批量推理
    echo "开始批量视频推理..."
    echo "数据文件: $DATA_FILE"
    echo "并发数: $CONCURRENCY"
    echo "FPS: $FPS"
    echo "最大Tokens: $MAX_TOKENS"
    echo "输出文件: $OUTPUT_FILE"
    echo ""
    
    python3 $(dirname "$0")/../core/video_benchmark.py --host $HOST_IP --port 8000 \
            --data-file "$DATA_FILE" \
            --output-file "$OUTPUT_FILE" \
            --concurrency $CONCURRENCY --fps $FPS --max-tokens $MAX_TOKENS \
            --model "$MODEL_NAME"
    
    # 推理完成，创建终止信号文件
    echo ""
    echo "推理完成，创建终止信号文件..."
    touch "$SIGNAL_FILE"
    echo "信号文件已创建: $SIGNAL_FILE"
    
    # 等待一段时间，让工作节点检测到信号
    echo "等待工作节点检测信号..."
    sleep 10
    
    # 终止本地服务
    echo "终止本地 vLLM 服务..."
    if [ -n "$VLLM_PID" ]; then
      kill $VLLM_PID 2>/dev/null
      sleep 3
      if ps -p $VLLM_PID > /dev/null 2>&1; then
        kill -9 $VLLM_PID 2>/dev/null
      fi
      echo "✓ vLLM 服务已终止"
    fi
    
    # 等待端口完全释放（4节点需要更多时间）
    echo "等待端口和资源完全释放..."
    CLEANUP_WAIT=${CLEANUP_WAIT:-200}  # 默认15秒，4节点建议20秒
    sleep $CLEANUP_WAIT
    
    # 清理信号文件
    rm -f "$SIGNAL_FILE"
    echo "✓ 清理完成"
  else
    echo "服务启动失败！"
    # 即使失败也创建信号文件，让工作节点退出
    touch "$SIGNAL_FILE"
  fi
else
  # 非 rank 0 节点，等待 vLLM 服务被终止（由监控进程处理）
  echo "[Node $NODE_RANK] 等待推理完成或终止信号..."
  if [ -n "$VLLM_PID" ]; then
    wait $VLLM_PID
  fi
  
  # 清理监控进程
  if [ -n "$MONITOR_PID" ]; then
    kill $MONITOR_PID 2>/dev/null
  fi
fi

echo "[Node $NODE_RANK] 脚本执行完成"

