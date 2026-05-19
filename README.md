# MOVA Caption Eval / Omni Eval Pipeline

面向 MOVA / Omni 视频描述模型的离线评测流水线。仓库将视频推理、预测结果对齐、多指标评测和最终 CSV 汇总放在同一套流程里，适合批量比较多个 checkpoint 在视频 caption 任务上的表现。

当前实现重点覆盖三类质量信号：

- 事件覆盖：预测描述是否覆盖 GT 中的关键视觉、动作、场景和音频事件。
- 文本冗余：预测描述是否重复、堆叠无增益信息，是否有清晰时序推进。
- 对话准确率：多说话人场景下，预测文本中的对话内容和说话人是否与 GT 对齐。

仓库地址：`https://github.com/0-693/mova-caption-eval`

## 功能概览

- 批量模型评测：用 `model_list.jsonl` 一次评测多个 checkpoint。
- 多数据集支持：通过 `configs/datasets.yaml`、`DATASET_SELECT` 或 `DATA_FILES` 切换 `single_speaker`、`multi_speaker` 或自定义 JSONL。
- 推理与评测解耦：既可以完整运行 vLLM 推理 + 评测，也可以 `SKIP_INFERENCE=1` 只评测已有推理结果。
- 可插拔指标：指标通过注册表接入，权重和启用状态由 YAML 控制。
- 并发评测：每个指标内部按样本异步并发，`skip-inference` 模式下还支持模型 x 数据集任务级并发。
- 统一输出：每个模型/数据集保留推理 JSONL、指标明细 JSON、最终汇总 CSV。
- 数据处理算子：`utils/ops/` 提供事件抽取、对话抽取、MTD ASR、ASR 修正、caption 润色和 JSONL 合并等可复用算子。

## 流水线架构

```text
model_list.jsonl
      |
      v
scripts/run_batch_pipeline.sh
      |
      +-- full mode -----------------------------------------------+
      |                                                            |
      |  scripts/serve_with_signal.sh                              |
      |      |                                                     |
      |      +-- start vLLM service for one model                   |
      |      +-- core/video_benchmark.py sends video requests       |
      |      +-- stop vLLM service after inference                  |
      |                                                            |
      +-- skip-inference mode -------------------------------------+
      |                                                            |
      |  reuse existing *_inference_*.jsonl under OUTPUT_DIR         |
      |                                                            |
      +------------------------------------------------------------+
      |
      v
core/data_loader.py
      |
      +-- normalize video paths
      +-- align predictions with GT by full path or basename
      +-- provide caption/events/dialog fields to metrics
      |
      v
core/metrics/
      |
      +-- event_recall
      +-- redundancy
      +-- cpper_wer
      |
      v
eval-output/batch_*/<model>/<dataset>/
      |
      +-- *_inference_*.jsonl
      +-- *_eval_event.json
      +-- *_eval_redundancy.json
      +-- *_eval_talk.json
      +-- final_summary_*.csv
```

完整推理模式中，主循环按 `模型 x 数据集` 运行。当前任务推理完成后，评测会提交到后台线程；下一轮推理开始前会收集上一个评测结果，从而形成“当前推理 + 上一任务评测”的流水线并行。

`SKIP_INFERENCE=1` 时不启动 vLLM，直接在 `OUTPUT_DIR/<model-slug>/<dataset>/` 下查找已有 `*_inference_*.jsonl` 并并发评测所有模型/数据集组合。

## 目录结构

```text
omni-eval-pipeline/
├── README.md
├── ARCHITECTURE.md                 # 架构与重构摘要
├── requirements.txt                # 评测侧 Python 依赖
├── model_list.jsonl                # 示例模型列表
├── model_list2.jsonl               # 另一组示例模型列表
├── configs/
│   ├── datasets.yaml               # 数据集选择配置
│   ├── default_metrics.yaml        # 指标启用和权重配置
│   └── reward_weights.yaml         # 兼容旧版 reward 权重格式
├── core/
│   ├── api_client.py               # 评测 LLM API 客户端、重试、JSON 解析
│   ├── data_loader.py              # 预测/GT JSONL 加载与对齐
│   ├── health_check.py             # vLLM 服务健康检查
│   ├── pipeline.py                 # 主评测流水线
│   ├── registry.py                 # 指标注册表
│   ├── video_benchmark.py          # OpenAI-compatible vLLM 批量视频推理
│   ├── cpper/                      # cpPER/cpWER 计算封装
│   └── metrics/
│       ├── base.py                 # 指标基类与样本级并发调度
│       ├── event_recall.py         # 事件召回/NLI 指标
│       ├── redundancy.py           # 文本冗余指标
│       └── cpper_wer.py            # 对话 cpPER/cpWER 指标
├── cpper/
│   ├── speaker_metrics.py          # 说话人级错误率工具
│   └── speaker_timestamp_utils.py
├── new-data/
│   ├── single_speaker.jsonl        # 单说话人评测数据
│   ├── multi_speaker.jsonl         # 多说话人评测数据
│   └── view.py                     # Streamlit 人工对比查看工具
├── scripts/
│   ├── run_batch_pipeline.sh       # 推荐入口脚本
│   ├── serve_with_signal.sh        # vLLM 启停、分布式 worker、信号清理
│   └── test_api.py                 # 评测 API 连通性检查
└── utils/
    ├── ops/                        # 统一接口的数据处理算子
    └── *.py                        # 历史/独立数据处理脚本
```

## 环境要求

### 基础评测依赖

评测侧依赖写在 `requirements.txt`：

```bash
python3 -m pip install -r requirements.txt
```

主要依赖：

- `aiohttp`：异步调用评测 LLM API。
- `tqdm`：处理进度展示。
- `pyyaml`：读取 YAML 配置。
- `pypinyin` 和 `python-Levenshtein`：对话错误率计算。

### 完整推理模式额外依赖

如果需要运行“推理 + 评测”完整流程，还需要运行环境已经具备：

- `vllm` 命令可用。
- `openai` Python 包可用，因为 `core/video_benchmark.py` 使用 `AsyncOpenAI` 请求 vLLM 的 OpenAI-compatible API。
- GPU 资源能够加载待评测模型。
- 视频路径对运行节点可见；多节点时所有 worker 需要共享相同文件系统路径。
- 多节点自动启动依赖 SSH 免密或可用的 SSH 配置。

### API 密钥

`event_recall`、`redundancy` 和 `cpper_wer` 都会调用 LLM API。推荐显式设置环境变量：

```bash
export INF_API_KEY="your_api_key"
export INF_API_BASE="https://your-openai-compatible-endpoint/v1"
export INF_MODEL="gpt-oss-120"
```

不要把真实密钥写入 README、配置文件或提交历史。

可以先运行连通性检查：

```bash
python3 scripts/test_api.py
```

## 输入数据格式

### 模型列表 JSONL

`MODEL_LIST` 指向一个 JSONL 文件，每行一个模型。支持 `model_path` 或 `model` 字段，`name` 可选。

```jsonl
{"model_path": "/path/to/checkpoint-800", "name": "full-data-refine-800"}
{"model_path": "/path/to/checkpoint-700", "name": "full-data-refine-700"}
```

字段说明：

| 字段 | 必需 | 说明 |
| --- | --- | --- |
| `model_path` | 是 | vLLM 加载的模型或 checkpoint 路径。也可用 `model` 字段代替。 |
| `name` | 否 | 汇总 CSV 中展示的模型名；缺省时使用模型路径 basename。 |

空行、以 `#` 或 `//` 开头的行会被忽略。

### 数据集 JSONL

推理输入和 GT 可以是同一个 JSONL，也可以分别指定 `DATA_FILES` 与 `GT_JSONLS`。常用字段如下：

| 字段 | 阶段 | 说明 |
| --- | --- | --- |
| `videos` | 推理/对齐 | 视频路径列表；推理阶段优先读取该字段。 |
| `video_path` | 推理/对齐 | 单个视频路径；当 `videos` 不存在时使用。 |
| `audios` | 推理 | 可选音频路径列表。 |
| `query` | 推理 | 发送给视频模型的 prompt；缺省时使用脚本默认 prompt。 |
| `caption` | GT | 标准视频描述。 |
| `events` | GT/指标 | 预抽取事件列表；存在时 `event_recall` 会直接使用，避免重复抽 GT 事件。 |
| `speech` / `dialog` / `dialogues` | GT/指标 | 对话标注列表，元素格式为 `{"speaker": "...", "content": "..."}`。 |
| `asr` / `mtd_transcription` | 数据处理 | ASR 或 MTD 结果，供 `utils/ops/` 中的修正/润色算子使用。 |

`core/data_loader.py` 会按以下规则对齐预测与 GT：

- 优先用规范化后的完整视频路径匹配。
- 完整路径找不到时，用视频文件 basename 匹配。
- 预测文本会从 `inference_result`、`generated_text`、`annotation`、`pred`、`answer`、`text`、`caption`、`output`、`generated`、`response` 中依次提取。
- 预测文本中的 `<think>...</think>` 内容会在评测前移除。
- 状态字段包含 `fail` 或 `error` 的预测记录会被跳过。

## 配置说明

### 数据集配置

默认入口脚本读取 `configs/datasets.yaml`：

```yaml
select: multi
data_dir: new-data
```

`select` 支持：

| 值 | 含义 |
| --- | --- |
| `single` / `single_speaker` | 只评测 `new-data/single_speaker.jsonl`。 |
| `multi` / `multi_speaker` | 只评测 `new-data/multi_speaker.jsonl`。 |
| `both` | 同时评测 single 和 multi。 |

也可以用 `files` 显式列出数据文件，优先级高于 `select`：

```yaml
data_dir: new-data
files:
  - single_speaker.jsonl
  - multi_speaker.jsonl
```

运行时可用环境变量覆盖：

```bash
export DATASET_SELECT=both
```

或直接指定文件：

```bash
export DATA_FILES="new-data/single_speaker.jsonl,new-data/multi_speaker.jsonl"
export GT_JSONLS="$DATA_FILES"
```

### 指标配置

默认指标配置在 `configs/default_metrics.yaml`：

```yaml
metrics:
  - name: event_recall
    weight: 1.0
    enabled: true
  - name: redundancy
    weight: 1.0
    enabled: true
  - name: cpper_wer
    weight: 1.0
    enabled: true
```

最终 `total_reward` 是所有成功指标按权重加权后的样本平均。可以通过 `METRICS_CONFIG` 指向自定义配置：

```bash
export METRICS_CONFIG=configs/default_metrics.yaml
```

## 快速开始

### 1. 检查 API

```bash
cd /path/to/omni-eval-pipeline
export INF_API_KEY="your_api_key"
export INF_API_BASE="https://your-openai-compatible-endpoint/v1"
export INF_MODEL="gpt-oss-120"
python3 scripts/test_api.py
```

### 2. 运行完整流程：推理 + 评测

```bash
cd /path/to/omni-eval-pipeline

export MODEL_LIST=model_list.jsonl
export DATASET_SELECT=multi
export INF_API_KEY="your_api_key"
export INF_API_BASE="https://your-openai-compatible-endpoint/v1"
export INF_MODEL="gpt-oss-120"

bash scripts/run_batch_pipeline.sh
```

这会对 `MODEL_LIST` 中的每个模型执行：

1. 启动 vLLM 服务。
2. 用 `core/video_benchmark.py` 对数据集逐条推理。
3. 停止 vLLM 服务并清理信号文件。
4. 对推理结果执行启用的指标。
5. 写入模型/数据集级明细和最终 CSV。

### 3. 只评测已有推理结果

已有 `*_inference_*.jsonl` 时，使用 `SKIP_INFERENCE=1` 避免重复启动 vLLM：

```bash
cd /path/to/omni-eval-pipeline

export MODEL_LIST=model_list.jsonl
export OUTPUT_DIR=eval-output/batch_20260310_044238
export SKIP_INFERENCE=1
export EVAL_WORKERS=4
export INF_API_KEY="your_api_key"

bash scripts/run_batch_pipeline.sh
```

`skip-inference` 模式会在以下位置查找预测文件：

```text
OUTPUT_DIR/<model-slug>/<dataset>/<model-slug>_<dataset>_inference_*.jsonl
OUTPUT_DIR/<model-slug>/**/*_inference_*.jsonl
```

如果找不到文件，该模型/数据集会在汇总中标记为错误。

### 4. 只评测单个数据集

```bash
export DATASET_SELECT=single
bash scripts/run_batch_pipeline.sh
```

或显式指定：

```bash
export DATA_FILES=new-data/multi_speaker.jsonl
export GT_JSONLS=new-data/multi_speaker.jsonl
bash scripts/run_batch_pipeline.sh
```

### 5. 直接调用 Python 主流程

不经过 shell 包装时，可以直接调用：

```bash
export PYTHONPATH="$(pwd):$PYTHONPATH"

python3 -m core.pipeline \
  --model-list model_list.jsonl \
  --data-files new-data/multi_speaker.jsonl \
  --gt-jsonls new-data/multi_speaker.jsonl \
  --output-dir eval-output/manual_run \
  --metrics-config configs/default_metrics.yaml \
  --skip-inference \
  --eval-workers 4
```

去掉 `--skip-inference` 后会进入完整推理模式，并调用 `scripts/serve_with_signal.sh`。

## 运行参数与环境变量

### 通用入口参数

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `MODEL_LIST` | `./model_list.jsonl` | 待评测模型列表。 |
| `DATASET_CONFIG` | `configs/datasets.yaml` | 数据集配置文件。 |
| `DATASET_SELECT` | 配置文件中的 `select` | `single`、`multi` 或 `both`。 |
| `DATA_FILES` | 由配置解析 | 推理数据 JSONL，多个文件用逗号分隔；设置后覆盖配置。 |
| `GT_JSONLS` | 与 `DATA_FILES` 相同 | GT JSONL，数量需与 `DATA_FILES` 一致；只有一个时会复用。 |
| `OUTPUT_DIR` | `eval-output/batch_YYYYMMDD_HHMMSS` | 输出根目录。 |
| `METRICS_CONFIG` | `configs/default_metrics.yaml` | 指标配置 YAML。 |
| `SKIP_INFERENCE` | `0` | `1` 表示跳过推理，只评测已有结果。 |
| `EVAL_WORKERS` | `4` | `skip-inference` 模式下模型/数据集任务级并发数。 |

### 评测 API 参数

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `INF_API_KEY` | 环境相关 | 评测 LLM API key。建议显式设置。 |
| `INF_API_BASE` | 空 | OpenAI-compatible endpoint；为空时使用代码内置端点池。 |
| `INF_MODEL` | `gpt-oss-120` | 评测用 LLM 名称。 |
| `REQUEST_TIMEOUT` | `300` | 单次 API 请求超时，单位秒。 |
| `EVAL_TEMPERATURE` | `0` | 评测 API temperature。 |
| `MAX_WORKERS` | `20` | 单指标样本级并发数。 |
| `MAX_RETRIES` | `5` | `utils/ops/` API 调用重试次数。 |

### 推理与 vLLM 参数

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `CONCURRENCY` | `16` | 视频推理请求并发数。 |
| `FPS` | `6` | 输入视频采样 FPS。 |
| `MAX_TOKENS` | `2048` | 单条 caption 生成最大 token 数。 |
| `TENSOR_PARALLEL_SIZE` | `4` | vLLM tensor parallel size。 |
| `NUM_GPUS_PER_NODE` | `8` | 每节点 GPU 数。 |
| `WORLD_SIZE` | 自动推导或 `1` | 机器数。 |
| `MASTER_ADDR` | `localhost` | 分布式主节点地址。 |
| `MASTER_PORT` | `29500` | 分布式主节点端口。 |
| `WORKER_HOSTS` | 空 | worker 主机列表，支持空格或逗号分隔。 |
| `AUTO_START_WORKERS` | 非 `0` 时启用 | rank 0 是否通过 SSH 自动拉起 worker。 |
| `CLEANUP_WAIT` | `20` | 推理结束后等待端口/GPU 资源释放的秒数。 |
| `KEEP_SIGNALS` | 未启用 | 通过 Python 参数 `--keep-signals` 保留信号目录；shell 入口未暴露该变量。 |

`scripts/serve_with_signal.sh` 会启动 vLLM 服务，健康检查通过后运行 `core/video_benchmark.py`，推理结束后写入信号文件通知 worker 退出并释放服务。

## 输出说明

一次运行会生成类似目录：

```text
eval-output/batch_20260310_044238/
├── checkpoint-800-1a2b3c4d/
│   └── multi_speaker/
│       ├── checkpoint-800-1a2b3c4d_multi_speaker_inference_20260310_044238.jsonl
│       ├── checkpoint-800-1a2b3c4d_multi_speaker_eval_event.json
│       ├── checkpoint-800-1a2b3c4d_multi_speaker_eval_redundancy.json
│       └── checkpoint-800-1a2b3c4d_multi_speaker_eval_talk.json
└── final_summary_20260310_044238.csv
```

### 推理 JSONL

`*_inference_*.jsonl` 每行包含：

| 字段 | 说明 |
| --- | --- |
| `video_path` | 当前样本视频路径。 |
| `videos` | 视频路径列表，便于后续路径匹配。 |
| `inference_result` | 模型生成 caption。 |
| `annotation` | 同 `inference_result`，兼容旧评测脚本。 |
| `tokens_used` | 请求总 token 数。 |
| `inference_time` | 单样本推理耗时，单位秒。 |
| `request_id` | 样本请求序号。 |
| `inference_error` | 失败时写入错误信息。 |

### 指标明细 JSON

每个指标会保存样本级细节：

| 文件 | 来源指标 | 主要内容 |
| --- | --- | --- |
| `*_eval_event.json` | `event_recall` | GT 事件、预测事件、missed/hallucinated/neutral 事件、NLI 判断。 |
| `*_eval_redundancy.json` | `redundancy` | 冗余分、重复片段、是否具有时序结构。 |
| `*_eval_talk.json` | `cpper_wer` | GT/Pred 对话、说话人映射、cpPER/cpWER/cpCER、CER 和错误统计。 |

### 汇总 CSV

`final_summary_*.csv` 每行对应一个模型 x 数据集。主要字段：

| 字段 | 含义 |
| --- | --- |
| `模型名称` | `model_list.jsonl` 中的 `name`。 |
| `模型路径` | checkpoint 路径。 |
| `数据集` | 数据集名，取自数据文件 stem。 |
| `primary_score` | 对话指标的综合错误率，越低越好。 |
| `cpPER` | 中文对话的 speaker-aware phoneme/character error rate。 |
| `cpWER` | 英文对话的 speaker-aware word error rate。 |
| `cpCER` / `cpcer` | 说话人映射后的字符错误率。 |
| `cer` | 不考虑说话人映射的普通 CER。 |
| `delta_cpcer` | `cpCER - cer`，用于观察说话人归属带来的额外错误。 |
| `event_reward` | 事件召回 reward，`1 - miss_rate`，越高越好。 |
| `EER` | `miss_rate + hull_rate`。 |
| `miss_rate` | GT 事件缺失率。 |
| `hull_rate` | 预测事件幻觉率。 |
| `neutral_rate` | 预测事件中 NLI 判断为 neutral 的比例。 |
| `redundancy_score` | LLM 冗余评分，0-10，越高越不冗余。 |
| `repetition_reward` | 当前实现为 `(redundancy_score - 10) / 10`。 |
| `total_reward` | 启用指标按权重聚合后的总 reward。 |
| `avg_length` | 预测 caption 平均字符长度。 |
| `推理和评测结果路径` | 对应明细文件目录。 |

## 内置指标

### `event_recall`

文件：`core/metrics/event_recall.py`

流程：

1. 将 GT caption 或 GT `events` 转为事件列表。
2. 将预测 caption 抽取为事件列表。
3. 用 NLI 判断预测 caption 是否蕴含每个 GT 事件。
4. 用 NLI 判断 GT caption 是否支持每个预测事件。
5. 输出 `miss_rate`、`hull_rate`、`neutral_rate`、`EER` 和 `event_reward`。

依赖字段：`events` 可选。若 GT 中没有 `events`，指标会调用 LLM 从 GT caption 中抽取。

### `redundancy`

文件：`core/metrics/redundancy.py`

流程：

1. 对预测 caption 去除 `<think>` 内容。
2. 调用 LLM 判断是否存在重复场景、重复事件、段落无增益或缺乏时序推进。
3. 输出 0-10 的 `score` 和样本级重复内容。

当前样本 reward 为 `score / 10`，汇总 CSV 中的 `repetition_reward` 由聚合逻辑计算为 `(score - 10) / 10`。

### `cpper_wer`

文件：`core/metrics/cpper_wer.py`

流程：

1. 基于 GT caption、GT 对话列表和预测 caption，调用 LLM 抽取 Pred 对话并建立 GT speaker 到 Pred speaker 的映射。
2. 合并同一说话人的全部内容。
3. 按语言分别计算中文 cpPER、英文 cpWER、其他文本 cpCER。
4. 对额外预测说话人计入插入错误。
5. 输出 `primary_score`、`cpPER`、`cpWER`、`cpCER`、`cer` 和 `delta_cpcer`。

依赖字段：`dialog` 或 `speech` / `dialogues` 中的有效说话人列表。没有对话标注时，该指标返回空结果。

## 扩展新指标

### 1. 新建指标实现

在 `core/metrics/` 下新增文件，例如 `my_metric.py`：

```python
from typing import Any

import aiohttp

from .base import EvalMetric
from ..api_client import call_api_json, strip_think
from ..registry import register_metric


@register_metric("my_metric")
class MyMetric(EvalMetric):
    async def eval_single(
        self,
        completion: str,
        solution: str,
        session: aiohttp.ClientSession,
        **kwargs: Any,
    ) -> dict[str, Any]:
        pred = strip_think(completion)
        gt = strip_think(solution)
        messages = [
            {"role": "system", "content": "你是一个评测助手，只输出 JSON。"},
            {"role": "user", "content": f"GT: {gt}\nPred: {pred}"},
        ]
        data = await call_api_json(messages, session, max_tokens=1024)
        score = float(data.get("score", 0.0)) if isinstance(data, dict) else 0.0
        score = max(0.0, min(1.0, score))
        return {"reward": score, "score": score}
```

`eval_single()` 可以返回：

- `float`：直接作为样本 reward。
- `dict`：必须包含 `reward`，其余字段会进入样本明细。

如需额外字段，可覆盖 `required_fields()`，但当前调度主要通过 `kwargs` 传入 `data_loader` 对齐出的 `dialog`、`events`、`speaker_annotation` 和 `video_path`。

### 2. 导入注册

在 `core/metrics/__init__.py` 中导入新文件：

```python
from . import my_metric
```

导入后装饰器 `@register_metric("my_metric")` 会自动写入注册表。

### 3. 配置启用

在 YAML 中增加：

```yaml
metrics:
  - name: my_metric
    weight: 1.0
    enabled: true
```

重新运行流水线后，主流程会自动加载该指标。

## 数据处理算子

`utils/ops/` 将若干历史数据处理逻辑整理为统一接口：

```python
from utils.ops import EventExtractor, DialogExtractor

item = {"caption": "...", "videos": ["/path/to/video.mp4"]}
item = EventExtractor().process_one(item)
item = DialogExtractor().process_one(item)
```

每个算子约定：

- `process_one(item)`：处理单条 dict 并返回更新后的 dict。
- `run(input_path, output_path, workers=...)`：批量处理 JSONL。

算子列表：

| 算子 | 输入 | 输出/作用 |
| --- | --- | --- |
| `EventExtractor` | `caption` | `events`、`n_events`。 |
| `DialogExtractor` | `caption` | `dialogues`、`n_dialogues`。 |
| `MTDExtractor` | `video_path` / `videos` | `asr`、`mtd_transcription`。 |
| `TalkEventExtractor` | `events` | `talk_events`、`talk_events_count`。 |
| `MergeOperator` | 多个 JSONL | 按视频路径合并字段。 |
| `CaptionAsrFixer` | `caption`、`dialog`、`asr` | 用 ASR 修正 caption 中的对话引用。 |
| `CaptionRefiner` | `caption`、`dialog`、`asr` | ASR 替换后调用 GPT 做最小限度润色。 |

这些算子适合在生成正式评测数据前进行预处理，不会自动参与 `scripts/run_batch_pipeline.sh` 主流程。

## 多节点推理说明

`scripts/serve_with_signal.sh` 支持单节点和多节点 vLLM。常见方式：

```bash
export WORKER_HOSTS="node2,node3,node4"
export MASTER_ADDR="node1"
export NUM_GPUS_PER_NODE=8
export TENSOR_PARALLEL_SIZE=4
export WORLD_SIZE=4

bash scripts/run_batch_pipeline.sh
```

也可以在项目上级目录或 `$HOME` 放置 `.nodes` 文件，第一行为主节点，其余行为 worker。脚本会在 rank 0 上读取 `.nodes` 并通过 SSH 启动 worker。

注意事项：

- 所有节点必须能访问相同的模型路径、数据路径和输出路径。
- 所有节点需要安装同版本 vLLM 和 Python 依赖。
- `MASTER_ADDR` 需要能被 worker 解析；解析失败时可直接设置为 IP。
- 推理结束后脚本通过共享信号目录通知 worker 退出，因此共享存储路径必须可写。

## 常见问题

### `模型列表不存在`

检查 `MODEL_LIST` 是否指向当前目录下存在的 JSONL：

```bash
export MODEL_LIST=/absolute/path/to/model_list.jsonl
```

### `数据文件不存在` 或 `GT 文件不存在`

`DATA_FILES` 和 `GT_JSONLS` 是逗号分隔列表。数量必须一致；如果 `GT_JSONLS` 只有一个文件，多个 `DATA_FILES` 会复用同一个 GT。

### `no_aligned_samples`

说明预测 JSONL 与 GT JSONL 没有成功对齐。优先检查：

- 预测文件是否包含 `video_path` 或 `videos`。
- GT 文件是否包含相同路径或相同 basename。
- 路径是否因为软链接、挂载点不同或 `file://` 前缀导致不一致。
- 预测文本字段是否为空，或是否只有失败状态。

### API 返回 401/403

检查：

- `INF_API_KEY` 是否已设置且未过期。
- `INF_API_BASE` 是否为 OpenAI-compatible `/v1` endpoint。
- `INF_MODEL` 是否是该 endpoint 可用的模型名。

可先运行：

```bash
python3 scripts/test_api.py
```

### vLLM 服务启动失败

检查：

- `vllm` 命令是否在当前环境可用。
- GPU 数量是否满足 `TENSOR_PARALLEL_SIZE` 和 `NUM_GPUS_PER_NODE`。
- 模型路径是否可读。
- 8000 端口和分布式 RPC 端口是否被占用。
- 多节点时 SSH、共享路径和 `MASTER_ADDR` 是否可用。

### `skip-inference` 找不到推理文件

确保目录结构和文件名符合主流程输出约定，或把 `OUTPUT_DIR` 指向已有 batch 根目录：

```text
OUTPUT_DIR/<model-slug>/<dataset>/*_inference_*.jsonl
```

`model-slug` 由 checkpoint basename 和模型路径 SHA1 前 8 位组成。如果模型路径变了，即使 basename 相同，slug 也会变化。

### `python3 -m core.pipeline` 导入失败

在仓库根目录运行，并设置 `PYTHONPATH`：

```bash
cd /path/to/omni-eval-pipeline
export PYTHONPATH="$(pwd):$PYTHONPATH"
python3 -m core.pipeline --help
```

## 版本控制与数据安全

- `eval-output/`、虚拟环境、缓存和日志默认不提交。
- 不要提交 API key、`.env`、模型权重、私有数据集或带有敏感路径/内容的日志。
- `model_list*.jsonl` 中的路径通常是本地集群路径；如果要公开仓库，建议替换为示例路径或在 README 中说明需要本地修改。
- 评测输出可能包含模型生成文本、GT caption、对话和视频路径；公开前应确认不含敏感数据。

## 推荐工作流

1. 准备或更新 `model_list.jsonl`。
2. 确认 `configs/datasets.yaml` 选择目标数据集。
3. 运行 `python3 scripts/test_api.py` 检查评测 API。
4. 小规模先跑 `SKIP_INFERENCE=1` 或单模型/单数据集验证输出结构。
5. 再运行完整 `bash scripts/run_batch_pipeline.sh`。
6. 查看 `final_summary_*.csv`，必要时打开指标明细 JSON 定位具体样本问题。
