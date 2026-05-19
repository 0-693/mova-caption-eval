# omni-eval-pipeline 架构与重构总结

## 一、核心架构

```
┌─────────────────────────────────────────────────────────────────┐
│                    可插拔评测框架                                  │
├─────────────────────────────────────────────────────────────────┤
│  推理层 (vLLM)  →  评测层 (多指标并发)  →  汇总 CSV                │
│  支持 skip-inference：仅评测已有推理结果                            │
└─────────────────────────────────────────────────────────────────┘
```

**分层设计**：推理与评测解耦，支持多数据集、多模型批量流水线，评测阶段多指标异步并发。

---

## 二、算子复用（`utils/ops/`）

将分散的数据处理脚本统一为**算子**，统一接口：`process_one(item)` + `run(input, output)`。

| 算子 | 功能 | 复用来源 |
|------|------|----------|
| EventExtractor | caption → events | event-oss |
| DialogExtractor | caption → dialogues | extract-dialogues-oss |
| MTDExtractor | video → asr, mtd_transcription | mtd_wrapper |
| TalkEventExtractor | events → talk_events | extract-talk-events |
| MergeOperator | 按 video_path 合并 JSONL | merge |
| **CaptionAsrFixer** | ASR 修正 caption 中对话引用 | fix_caption_with_asr |
| **CaptionRefiner** | ASR 替换 + GPT 润色 | refine_caption_with_gpt |

**共享模块**：`_io.py`（JSONL 读写、字段提取）、`_api.py`（多端点 API 调用），算子间复用，避免重复实现。

---

## 三、评测指标接入（3 步）

| 步骤 | 操作 |
|------|------|
| 1 | 新建 `core/metrics/xxx.py`，继承 `EvalMetric`，实现 `eval_single()`，用 `@register_metric("xxx")` 装饰 |
| 2 | 在 `core/metrics/__init__.py` 中 `from . import xxx` |
| 3 | 在 `configs/default_metrics.yaml` 中增加 `{name: xxx, weight: 1.0, enabled: true}` |

**便捷性**：基类负责并发、session、异常；只需实现单样本评分逻辑；YAML 控制启用/权重，无需改流水线代码。

---

## 四、关键改进点

| 方面 | 改进 |
|------|------|
| **API 调用** | 多端点负载均衡，单点失败自动切换 |
| **评测并发** | 指标级 + 任务级异步，skip-inference 时多任务并行 |
| **算子统一** | 7 个算子统一接口，可组合为数据预处理流水线 |
| **指标扩展** | 注册制 + 配置驱动，新增指标不改主流程 |

---

## 五、一句话总结

> **算子统一接口、共享 I/O/API；指标注册即用、YAML 配置即生效；推理与评测解耦，支持 skip-inference 与多任务并发。**
