#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量模型评测流水线 - 可插拔评测框架，支持多数据集
流水线并行策略：
  推理 [模型N, 数据集K] 运行时，后台同时执行 [模型N, 数据集K-1] 或 [模型N-1, 数据集last] 的评测
  即"当前推理 × 上一份推理结果的评测"两路并行，最大化 GPU 利用率
  评测阶段：多指标异步并发、skip-inference 时多任务并发
"""

import os
import sys
import csv
import json
import hashlib
import argparse
import asyncio
import subprocess
import logging
import shutil
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Any, Optional, Tuple

try:
    import yaml
except ImportError:
    yaml = None

from .data_loader import load_aligned_data, load_jsonl
from .registry import get_metric, METRICS_REGISTRY

from . import metrics  # noqa: F401 — 触发指标注册

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("pipeline")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
CONFIGS_DIR = PROJECT_ROOT / "configs"
SERVE_SCRIPT = SCRIPTS_DIR / "serve_with_signal.sh"


# ======================== 工具函数 ========================

def slugify(model_path: str) -> str:
    p = Path(str(model_path).rstrip("/"))
    name = p.name or "model"
    short = hashlib.sha1(str(model_path).encode()).hexdigest()[:8]
    safe = "".join(c if c.isalnum() or c in "-_." else "-" for c in name).strip("-_.")
    return f"{safe or 'model'}-{short}"


def load_model_list(jsonl_path: str) -> List[Dict[str, Any]]:
    models = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("//"):
                continue
            try:
                item = json.loads(line)
                mp = item.get("model_path") or item.get("model")
                if mp:
                    models.append({"model_path": mp, "model_name": item.get("name", Path(mp).name)})
            except json.JSONDecodeError:
                continue
    logger.info(f"加载了 {len(models)} 个模型")
    return models


def load_metrics_config(config_path: Optional[str] = None) -> List[Dict]:
    if config_path is None:
        config_path = os.getenv("METRICS_CONFIG") or str(CONFIGS_DIR / "default_metrics.yaml")
    if config_path and os.path.exists(config_path) and yaml:
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
                if cfg and "metrics" in cfg:
                    return cfg["metrics"]
        except Exception as e:
            logger.warning(f"加载指标配置失败: {e}")
    return [
        {"name": "event_recall", "weight": 1.0, "enabled": True},
        {"name": "redundancy", "weight": 1.0, "enabled": True},
        {"name": "cpper_wer", "weight": 1.0, "enabled": True},
    ]


def parse_dataset_args(args) -> List[Tuple[str, str, str]]:
    """
    解析数据集参数，返回 [(data_file, gt_jsonl, dataset_name), ...]
    支持逗号分隔的多数据集，也兼容单数据集
    """
    data_files = [s.strip() for s in args.data_files.split(",") if s.strip()]
    gt_jsonls = [s.strip() for s in args.gt_jsonls.split(",") if s.strip()]

    if len(gt_jsonls) == 1 and len(data_files) > 1:
        gt_jsonls = gt_jsonls * len(data_files)
    if len(gt_jsonls) != len(data_files):
        logger.error(f"data-files({len(data_files)}) 与 gt-jsonls({len(gt_jsonls)}) 数量不一致")
        sys.exit(1)

    return [(df, gt, Path(df).stem) for df, gt in zip(data_files, gt_jsonls)]


# ======================== 推理 ========================

def run_inference(model_path: str, data_file: str, output_file: Path,
                  signal_dir: Path, args) -> int:
    env = os.environ.copy()
    env.update({
        "MODEL": model_path,
        "DATA_FILE": data_file,
        "OUTPUT_FILE": str(output_file),
        "CONCURRENCY": str(args.concurrency),
        "FPS": str(args.fps),
        "MAX_TOKENS": str(args.max_tokens),
        "TENSOR_PARALLEL_SIZE": str(args.tensor_parallel_size),
        "NUM_GPUS_PER_NODE": str(args.num_gpus_per_node),
        "WORLD_SIZE": str(args.world_size),
        "SIGNAL_DIR": str(signal_dir),
        "CLEANUP_WAIT": str(args.cleanup_wait),
    })
    proc = subprocess.run(
        ["bash", str(SERVE_SCRIPT)], env=env,
        cwd=str(PROJECT_ROOT), stdout=sys.stdout, stderr=sys.stderr,
    )
    return 0 if proc.returncode == 0 and output_file.exists() else (proc.returncode or 1)


def find_inference_file(search_dir: Path, model_slug: str, dataset_name: str = "") -> Optional[Path]:
    """查找已有的推理结果文件（skip-inference 模式）"""
    if not search_dir.exists():
        return None
    patterns = [
        f"*{dataset_name}*inference*.jsonl",
        f"{model_slug}_inference_*.jsonl",
        "*_inference_*.jsonl",
        "*.jsonl",
    ]
    for pat in patterns:
        matches = sorted(search_dir.glob(pat), key=lambda p: p.stat().st_mtime, reverse=True)
        if matches:
            return matches[0]
    return None


# ======================== 评测 ========================

def _aggregate_metric_results(
    completions: List,
    metrics_config: List[Dict],
    metric_results: Dict[str, tuple],
) -> Dict[str, Any]:
    """聚合各指标结果：per-sample rewards + 详细聚合数据"""
    results = {}
    total_weights = 0.0
    weighted_sum = [0.0] * len(completions)

    for name, (rewards, weight, sample_details) in metric_results.items():
        if rewards is None or len(rewards) != len(completions):
            continue
        results[name] = {"rewards": rewards, "weight": weight, "sample_details": sample_details}
        for i, r in enumerate(rewards):
            weighted_sum[i] += weight * r
        total_weights += weight

    if total_weights <= 0:
        return {"error": "no_metrics_succeeded", "results": results, "n_samples": len(completions)}

    avg_rewards = [s / total_weights for s in weighted_sum]

    aggregated = _compute_aggregated_stats(results)

    return {
        "results": results,
        "aggregated": aggregated,
        "total_reward": sum(avg_rewards) / len(avg_rewards),
        "n_samples": len(completions),
    }


def _compute_aggregated_stats(results: Dict) -> Dict[str, Any]:
    """从 per-sample details 聚合出 CSV 需要的汇总统计"""
    agg: Dict[str, Any] = {}

    # --- event_recall ---
    ev = results.get("event_recall", {})
    ev_details = ev.get("sample_details", [])
    if ev_details:
        ok = [d for d in ev_details if "error" not in d and "gt_events" in d]
        if ok:
            total_gt = sum(d["gt_events"] for d in ok)
            total_pred = sum(d["pred_events"] for d in ok)
            total_missed = sum(d["missed"] for d in ok)
            total_hull = sum(d["hallucinated"] for d in ok)
            total_neutral = sum(d["neutral"] for d in ok)
            miss_rate = total_missed / total_gt if total_gt > 0 else 0.0
            hull_rate = total_hull / total_pred if total_pred > 0 else 0.0
            neutral_rate = total_neutral / total_pred if total_pred > 0 else 0.0
            event_reward = 1.0 - miss_rate
            agg["event_reward"] = event_reward
            agg["EER"] = miss_rate + hull_rate
            agg["miss_rate"] = miss_rate
            agg["hull_rate"] = hull_rate
            agg["neutral_rate"] = neutral_rate

    # --- redundancy ---
    red = results.get("redundancy", {})
    red_details = red.get("sample_details", [])
    if red_details:
        ok = [d for d in red_details if "error" not in d and "score" in d]
        if ok:
            scores = [d["score"] for d in ok]
            avg_score = sum(scores) / len(scores)
            agg["redundancy_score"] = avg_score
            agg["repetition_reward"] = (avg_score - 10.0) / 10.0

    # --- cpper_wer (加权平均：跨样本汇总 total_errors / total_denominator) ---
    talk = results.get("cpper_wer", {})
    talk_details = talk.get("sample_details", [])
    if talk_details:
        ok = [d for d in talk_details if "error" not in d and "primary_score" in d]
        if ok:
            chinese_total_chars = sum(d.get("chinese_chars", 0) for d in ok)
            chinese_total_errors = sum(d.get("chinese_errors", 0) for d in ok)
            english_total_words = sum(d.get("english_words", 0) for d in ok)
            english_total_errors = sum(d.get("english_errors", 0) for d in ok)
            other_total_chars = sum(d.get("other_chars", 0) for d in ok)
            other_total_errors = sum(d.get("other_errors", 0) for d in ok)

            total_errors = chinese_total_errors + english_total_errors + other_total_errors
            total_denominator = chinese_total_chars + english_total_words + other_total_chars
            primary_score = 100.0 * total_errors / total_denominator if total_denominator > 0 else 0.0

            avg_cpper = 100.0 * chinese_total_errors / chinese_total_chars if chinese_total_chars > 0 else 0.0
            avg_cpwer = 100.0 * english_total_errors / english_total_words if english_total_words > 0 else 0.0
            avg_cpcer = 100.0 * other_total_errors / other_total_chars if other_total_chars > 0 else 0.0

            total_cpcer_chars = sum(d.get("cpcer_chars", 0) for d in ok)
            total_cpcer_errors = sum(d.get("cpcer_errors", 0) for d in ok)
            avg_cpcer = 100.0 * total_cpcer_errors / total_cpcer_chars if total_cpcer_chars > 0 else avg_cpcer

            total_cer_chars = sum(d.get("cer_chars", 0) for d in ok)
            total_cer_errors = sum(d.get("cer_errors", 0) for d in ok)
            avg_cer = 100.0 * total_cer_errors / total_cer_chars if total_cer_chars > 0 else 0.0

            avg_delta = avg_cpcer - avg_cer

            agg["primary_score"] = primary_score
            agg["cpPER"] = avg_cpper
            agg["cpWER"] = avg_cpwer
            agg["cpCER"] = avg_cpcer
            agg["cer"] = avg_cer
            agg["cpcer"] = avg_cpcer
            agg["delta_cpcer"] = avg_delta

    return agg


async def run_evaluation_async(
    pred_jsonl: Path,
    gt_jsonl: str,
    metrics_config: List[Dict],
) -> Dict[str, Any]:
    """
    异步并发评测：多指标并行执行，每个指标内部已用 asyncio 并发样本
    """
    completions, solution, extra = load_aligned_data(str(pred_jsonl), gt_jsonl)
    if not completions:
        return {"error": "no_aligned_samples", "n_samples": 0}

    enabled = [
        m for m in metrics_config
        if m.get("enabled", True)
        and m.get("name")
        and m["name"] in METRICS_REGISTRY
    ]
    if not enabled:
        return {"error": "no_enabled_metrics", "n_samples": len(completions)}

    async def _run_one_metric(mcfg: Dict) -> Tuple[str, Optional[List[float]], float, List[Dict]]:
        name = mcfg["name"]
        weight = float(mcfg.get("weight", 1.0))
        try:
            metric = get_metric(name)
            loop = asyncio.get_event_loop()
            rewards = await loop.run_in_executor(
                None,
                lambda m=metric, c=completions, s=solution, e=extra: m(completions=c, solution=s, **e),
            )
            details = getattr(metric, "sample_details", [])
            if len(rewards) != len(completions):
                logger.warning(f"指标 {name} 返回长度不匹配")
                return name, None, weight, []
            return name, rewards, weight, details
        except Exception as e:
            logger.warning(f"指标 {name} 执行失败: {e}")
            return name, None, weight, []

    tasks = [_run_one_metric(m) for m in enabled]
    raw_results = await asyncio.gather(*tasks, return_exceptions=True)

    metric_results = {}
    for i, r in enumerate(raw_results):
        if isinstance(r, Exception):
            logger.warning(f"指标 {enabled[i]['name']} 异常: {r}")
            continue
        name, rewards, weight, details = r
        metric_results[name] = (rewards, weight, details)

    return _aggregate_metric_results(completions, metrics_config, metric_results)


def run_evaluation(
    pred_jsonl: Path,
    gt_jsonl: str,
    metrics_config: List[Dict],
    concurrent_metrics: bool = True,
) -> Dict[str, Any]:
    """
    运行评测。concurrent_metrics=True 时多指标异步并发执行
    """
    if concurrent_metrics:
        return asyncio.run(
            run_evaluation_async(pred_jsonl, gt_jsonl, metrics_config)
        )
    completions, solution, extra = load_aligned_data(str(pred_jsonl), gt_jsonl)
    if not completions:
        return {"error": "no_aligned_samples", "n_samples": 0}

    metric_results = {}
    for mcfg in metrics_config:
        if not mcfg.get("enabled", True):
            continue
        name = mcfg.get("name")
        weight = float(mcfg.get("weight", 1.0))
        if not name or name not in METRICS_REGISTRY:
            logger.warning(f"未知或未注册的指标: {name}")
            continue
        try:
            metric = get_metric(name)
            rewards = metric(completions=completions, solution=solution, **extra)
            details = getattr(metric, "sample_details", [])
            if len(rewards) != len(completions):
                logger.warning(f"指标 {name} 返回长度不匹配")
                continue
            metric_results[name] = (rewards, weight, details)
        except Exception as e:
            logger.warning(f"指标 {name} 执行失败: {e}")

    return _aggregate_metric_results(completions, metrics_config, metric_results)


def calculate_length_stats(path: Path) -> Dict:
    items = load_jsonl(str(path))
    lengths = []
    for obj in items:
        for key in ("inference_result", "annotation", "pred", "answer", "text", "caption", "output"):
            v = obj.get(key)
            if isinstance(v, str) and v.strip():
                lengths.append(len(v.strip()))
                break
    if not lengths:
        return {}
    return {"avg_length": sum(lengths) / len(lengths)}


def write_intermediate_jsons(inf_path: Path, eval_result: Dict[str, Any], model_slug: str, dataset_name: str) -> None:
    """
    将评测中间结果写入 JSON 文件，效仿 omni-eval-multitalk 的 *_eval_event.json / *_eval_redundancy.json / *_eval_talk.json
    便于查看 events、dialog 等详细记录
    """
    if not inf_path or not eval_result or eval_result.get("error"):
        return
    results = eval_result.get("results", {})
    out_dir = Path(inf_path).parent
    prefix = f"{model_slug}_{dataset_name}"

    def _safe_write(path: Path, data: list) -> None:
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            logger.info(f"  中间结果已保存: {path.name}")
        except Exception as e:
            logger.warning(f"  写入 {path.name} 失败: {e}")

    ev = results.get("event_recall", {})
    details = ev.get("sample_details", [])
    if details:
        _safe_write(out_dir / f"{prefix}_eval_event.json", details)

    red = results.get("redundancy", {})
    details = red.get("sample_details", [])
    if details:
        _safe_write(out_dir / f"{prefix}_eval_redundancy.json", details)

    talk = results.get("cpper_wer", {})
    details = talk.get("sample_details", [])
    if details:
        _safe_write(out_dir / f"{prefix}_eval_talk.json", details)


# ======================== CSV 汇总 ========================

def write_summary_csv(all_results: List[Dict], csv_path: Path, metrics_config: List[Dict]):
    fieldnames = [
        "模型名称", "模型路径", "数据集",
        "primary_score", "cpPER", "cpWER", "cpCER",
        "delta_cpcer", "cer", "cpcer",
        "event_reward", "EER", "miss_rate", "hull_rate", "neutral_rate",
        "redundancy_score", "repetition_reward",
        "total_reward", "avg_length",
        "推理和评测结果路径", "父记录",
    ]

    def _fmt(x, precision=6):
        if x is None:
            return ""
        try:
            return f"{float(x):.{precision}f}"
        except Exception:
            return str(x)

    rows = []
    for res in all_results:
        row = {
            "模型名称": res.get("model_name", ""),
            "模型路径": res.get("model_path", ""),
            "数据集": res.get("dataset_name", ""),
        }
        eval_data = res.get("evaluation")
        has_error = (res.get("error") and not eval_data) or (eval_data and eval_data.get("error"))

        if has_error:
            for f in fieldnames:
                if f not in row:
                    row[f] = "ERROR" if f not in ("推理和评测结果路径", "父记录", "avg_length") else ""
        elif eval_data:
            agg = eval_data.get("aggregated", {})

            row["primary_score"] = _fmt(agg.get("primary_score"))
            row["cpPER"] = _fmt(agg.get("cpPER"), 4)
            row["cpWER"] = _fmt(agg.get("cpWER"), 4)
            row["cpCER"] = _fmt(agg.get("cpCER"), 4)
            row["delta_cpcer"] = _fmt(agg.get("delta_cpcer"), 2)
            row["cer"] = _fmt(agg.get("cer"), 2)
            row["cpcer"] = _fmt(agg.get("cpcer"), 2)

            row["event_reward"] = _fmt(agg.get("event_reward"), 4)
            row["EER"] = _fmt(agg.get("EER"), 4)
            row["miss_rate"] = _fmt(agg.get("miss_rate"))
            row["hull_rate"] = _fmt(agg.get("hull_rate"))
            row["neutral_rate"] = _fmt(agg.get("neutral_rate"))

            row["redundancy_score"] = _fmt(agg.get("redundancy_score"), 4)
            row["repetition_reward"] = _fmt(agg.get("repetition_reward"), 4)

            row["total_reward"] = _fmt(eval_data.get("total_reward"))

        row["avg_length"] = _fmt(res.get("length_stats", {}).get("avg_length"))

        inf_out = res.get("inference_output", "")
        row["推理和评测结果路径"] = str(Path(inf_out).parent) if inf_out else ""
        row["父记录"] = ""

        rows.append(row)

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    logger.info(f"汇总 CSV 已保存: {csv_path}")


# ======================== 主流程 ========================

async def _run_skip_inference_async(
    models: List[Dict],
    datasets: List[Tuple[str, str, str]],
    output_root: Path,
    batch_ts: str,
    metrics_config: List[Dict],
    eval_workers: int,
) -> List[Dict]:
    """
    skip-inference 模式：异步并发评测所有模型×数据集
    """
    eval_sem = asyncio.Semaphore(eval_workers)
    entries: List[Dict[str, Any]] = []

    for model_info in models:
        model_path = model_info["model_path"]
        model_name = model_info["model_name"]
        model_slug = slugify(model_path)

        for data_file, gt_jsonl, dataset_name in datasets:
            ds_dir = output_root / model_slug / dataset_name
            inf_file = ds_dir / f"{model_slug}_{dataset_name}_inference_{batch_ts}.jsonl"

            if not inf_file.exists():
                found = find_inference_file(ds_dir, model_slug, dataset_name)
                if found is None:
                    found = find_inference_file(output_root / model_slug, model_slug, dataset_name)
                if found is None:
                    logger.warning(f"  ⚠️ 未找到推理文件: {model_name} / {dataset_name}")
                    entries.append({
                        "model_path": model_path,
                        "model_name": model_name,
                        "model_slug": model_slug,
                        "dataset_name": dataset_name,
                        "error": "inference_file_not_found",
                    })
                    continue
                inf_file = found

            entry = {
                "model_path": model_path,
                "model_name": model_name,
                "model_slug": model_slug,
                "dataset_name": dataset_name,
                "inference_output": str(inf_file),
                "length_stats": calculate_length_stats(inf_file),
            }
            entries.append(entry)

    async def _eval_one(entry: Dict, inf_path: Path, gt: str) -> tuple:
        async with eval_sem:
            logger.info(f"  📤 评测: {entry['model_name']} × {entry['dataset_name']}")
            result = await run_evaluation_async(inf_path, gt, metrics_config)
            return (entry, result)

    tasks = []
    for entry in entries:
        if entry.get("error"):
            continue
        inf_path = Path(entry["inference_output"])
        gt_jsonl = next((gt for _, gt, dn in datasets if dn == entry["dataset_name"]), "")
        tasks.append(_eval_one(entry, inf_path, gt_jsonl))

    # 并发执行所有评测任务
    raw_results = await asyncio.gather(*tasks, return_exceptions=True)

    for r in raw_results:
        if isinstance(r, Exception):
            logger.error(f"  ❌ 评测异常: {r}")
            continue
        entry, eval_result = r
        entry["evaluation"] = eval_result
        write_intermediate_jsons(
            Path(entry["inference_output"]),
            eval_result,
            entry["model_slug"],
            entry["dataset_name"],
        )
        tr = eval_result.get("total_reward")
        if tr is not None:
            logger.info(f"  ✅ {entry['model_name']} × {entry['dataset_name']}: total_reward={tr:.4f}")
        else:
            logger.warning(f"  ⚠️ {entry['model_name']} × {entry['dataset_name']}: {eval_result.get('error')}")

    # 保持与主循环相同的顺序：按 models × datasets 遍历
    ordered = []
    for model_info in models:
        model_slug = slugify(model_info["model_path"])
        for _, _, dataset_name in datasets:
            for e in entries:
                if e.get("model_slug") == model_slug and e.get("dataset_name") == dataset_name:
                    ordered.append(e)
                    break

    return ordered


def main():
    parser = argparse.ArgumentParser(description="批量模型评测流水线（可插拔框架，支持多数据集，推理/评测并行）")
    parser.add_argument("--model-list", required=True, help="模型列表 JSONL")
    parser.add_argument("--data-files", required=True,
                        help="推理数据 JSONL（逗号分隔支持多数据集，如 single.jsonl,multi.jsonl）")
    parser.add_argument("--gt-jsonls", required=True,
                        help="GT 文件（逗号分隔，与 data-files 一一对应；若只有一个则复用）")
    parser.add_argument("--output-dir", required=True, help="输出根目录")
    parser.add_argument("--metrics-config", default=None, help="指标配置 YAML")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--fps", type=int, default=6)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--tensor-parallel-size", type=int, default=4)
    parser.add_argument("--num-gpus-per-node", type=int, default=8)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--cleanup-wait", type=int, default=20)
    parser.add_argument("--skip-inference", action="store_true", help="跳过推理，仅评测")
    parser.add_argument("--eval-workers", type=int, default=4,
                        help="skip-inference 时并发评测任务数 (默认 4)")
    parser.add_argument("--keep-signals", action="store_true")
    args = parser.parse_args()

    if not SERVE_SCRIPT.exists() and not args.skip_inference:
        logger.error(f"推理脚本不存在: {SERVE_SCRIPT}")
        sys.exit(1)

    models = load_model_list(args.model_list)
    if not models:
        logger.error("模型列表为空")
        sys.exit(1)

    datasets = parse_dataset_args(args)
    for df, gt, name in datasets:
        if not os.path.isfile(df):
            logger.error(f"数据文件不存在: {df}")
            sys.exit(1)
        if not os.path.isfile(gt):
            logger.error(f"GT 文件不存在: {gt}")
            sys.exit(1)
    logger.info(f"数据集: {[name for _, _, name in datasets]}")

    metrics_config = load_metrics_config(args.metrics_config)
    logger.info(f"启用指标: {[m['name'] for m in metrics_config if m.get('enabled', True)]}")

    output_root = Path(args.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    signal_base = PROJECT_ROOT / ".signals_batch"
    signal_base.mkdir(parents=True, exist_ok=True)
    batch_ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    all_results: List[Dict] = []

    # ── skip-inference：异步并发评测所有任务 ─────────────────────────────────
    if args.skip_inference:
        logger.info(f"skip-inference 模式: 并发评测 (eval_workers={args.eval_workers})")
        all_results = asyncio.run(_run_skip_inference_async(
            models, datasets, output_root, batch_ts,
            metrics_config, args.eval_workers,
        ))
        summary_csv = output_root / f"final_summary_{batch_ts}.csv"
        write_summary_csv(all_results, summary_csv, metrics_config)
        success = sum(1 for r in all_results if not r.get("error") and r.get("evaluation") and not r["evaluation"].get("error"))
        logger.info(f"\n{'='*70}")
        logger.info(f"流水线完成  成功={success}/{len(all_results)}  汇总: {summary_csv}")
        logger.info(f"{'='*70}")
        return

    # ── 评测后台线程（max_workers=1）────────────────────────────────────────
    # 任意时刻只有一个评测任务在后台运行，与当前推理形成流水线并行：
    #   [推理 N+1] × [评测 N]  同时进行
    # ─────────────────────────────────────────────────────────────────────────
    eval_executor = ThreadPoolExecutor(max_workers=1)
    pending_future = None      # 后台评测的 Future
    pending_meta: Dict = {}    # 对应的元信息，用于组装最终 entry

    def _collect_pending():
        """收集上一个后台评测结果，写入 all_results"""
        nonlocal pending_future, pending_meta
        if pending_future is None:
            return
        logger.info(f"  ⏳ 等待后台评测完成: {pending_meta.get('model_name')} / {pending_meta.get('dataset_name')}")
        try:
            eval_result = pending_future.result()
            pending_meta["evaluation"] = eval_result
            write_intermediate_jsons(
                Path(pending_meta.get("inference_output", "")),
                eval_result,
                pending_meta.get("model_slug", ""),
                pending_meta.get("dataset_name", ""),
            )
            tr = eval_result.get("total_reward")
            if tr is not None:
                logger.info(f"  ✅ 评测完成: total_reward={tr:.4f} ({eval_result.get('n_samples',0)} 样本)")
            else:
                logger.warning(f"  ⚠️ 评测完成但有错误: {eval_result.get('error')}")
        except Exception as e:
            logger.error(f"  ❌ 后台评测异常: {e}")
            pending_meta["evaluation"] = {"error": str(e)}
        all_results.append(pending_meta)
        pending_future = None
        pending_meta = {}

    # ── 主循环：模型 × 数据集 ─────────────────────────────────────────────
    for m_idx, model_info in enumerate(models, 1):
        model_path = model_info["model_path"]
        model_name = model_info["model_name"]
        model_slug = slugify(model_path)

        logger.info(f"\n{'#'*70}")
        logger.info(f"[{m_idx}/{len(models)}] 模型: {model_name}")
        logger.info(f"{'#'*70}")

        for d_idx, (data_file, gt_jsonl, dataset_name) in enumerate(datasets, 1):
            logger.info(f"\n  --- 数据集 [{d_idx}/{len(datasets)}]: {dataset_name} ---")

            ds_dir = output_root / model_slug / dataset_name
            ds_dir.mkdir(parents=True, exist_ok=True)
            inf_file = ds_dir / f"{model_slug}_{dataset_name}_inference_{batch_ts}.jsonl"

            # ── 步骤 1：收集上一个任务的评测结果（在本次推理开始前完成）──────
            # 此时上一份推理已经完成，评测大概率也已完成；若未完成则在此阻塞等待
            _collect_pending()

            # ── 步骤 2：推理 ─────────────────────────────────────────────────
            if not args.skip_inference:
                signal_dir = signal_base / f"{model_slug}_{dataset_name}_{batch_ts}"
                signal_dir.mkdir(parents=True, exist_ok=True)

                logger.info(f"  🚀 开始推理: {model_name} × {dataset_name}")
                rc = run_inference(model_path, data_file, inf_file, signal_dir, args)

                if not args.keep_signals:
                    shutil.rmtree(signal_dir, ignore_errors=True)

                if rc != 0:
                    logger.warning(f"  ❌ 推理失败 (rc={rc}): {model_name} / {dataset_name}")
                    all_results.append({
                        "model_path": model_path,
                        "model_name": model_name,
                        "model_slug": model_slug,
                        "dataset_name": dataset_name,
                        "error": f"inference_failed_{rc}",
                    })
                    continue
                logger.info(f"  ✅ 推理完成: {inf_file.name}")
            else:
                # skip-inference：查找已有文件
                if not inf_file.exists():
                    found = find_inference_file(ds_dir, model_slug, dataset_name)
                    if found is None:
                        found = find_inference_file(output_root / model_slug, model_slug, dataset_name)
                    if found is None:
                        logger.warning(f"  ⚠️ 未找到推理文件: {ds_dir}")
                        all_results.append({
                            "model_path": model_path,
                            "model_name": model_name,
                            "model_slug": model_slug,
                            "dataset_name": dataset_name,
                            "error": "inference_file_not_found",
                        })
                        continue
                    inf_file = found
                logger.info(f"  ⏭️  跳过推理，使用: {inf_file.name}")

            # ── 步骤 3：将评测提交到后台线程 ─────────────────────────────────
            # 下一轮推理开始时，这个后台评测与之并行执行
            entry: Dict[str, Any] = {
                "model_path": model_path,
                "model_name": model_name,
                "model_slug": model_slug,
                "dataset_name": dataset_name,
                "inference_output": str(inf_file),
                "length_stats": calculate_length_stats(inf_file),
            }
            logger.info(f"  📤 提交后台评测: {model_name} × {dataset_name}")
            pending_future = eval_executor.submit(run_evaluation, inf_file, gt_jsonl, metrics_config)
            pending_meta = entry

    # ── 最后一个任务：推理已无后续，直接等待评测完成 ──────────────────────
    _collect_pending()

    eval_executor.shutdown(wait=True)

    # ── 汇总 CSV ─────────────────────────────────────────────────────────────
    summary_csv = output_root / f"final_summary_{batch_ts}.csv"
    write_summary_csv(all_results, summary_csv, metrics_config)

    success = sum(1 for r in all_results if not r.get("error") and r.get("evaluation") and not r["evaluation"].get("error"))
    logger.info(f"\n{'='*70}")
    logger.info(f"流水线完成  成功={success}/{len(all_results)}  汇总: {summary_csv}")
    logger.info(f"{'='*70}")


if __name__ == "__main__":
    main()
