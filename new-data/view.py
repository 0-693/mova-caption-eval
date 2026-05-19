#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Streamlit：基线 vs caption+ASR 对话抽取结果对比。
逐条查看，点选「基线更好 / 差不多 / ASR版更好」，统计比例并导出给学长看。

必须用 streamlit 启动，不要用 python 直接运行，否则会报 missing ScriptRunContext。
"""
import json
import os
from pathlib import Path

import streamlit as st

# 若用 python xxx.py 直接运行会报 missing ScriptRunContext，请改用：streamlit run compare_dialogues_app.py

# ---------- 工具 ----------
def load_jsonl(path: str) -> list[dict]:
    if not path or not os.path.isfile(path.strip()):
        return []
    out = []
    with open(path.strip(), "r", encoding="utf-8-sig") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                out.append(json.loads(s))
            except json.JSONDecodeError:
                continue
    return out


def video_key(obj: dict) -> str:
    v = obj.get("videos") or []
    if isinstance(v, list) and v and isinstance(v[0], str):
        return (v[0] or "").strip()
    return ""


def get_dialogues(obj: dict) -> list[dict]:
    d = obj.get("dialogues") or obj.get("dialog") or []
    return d if isinstance(d, list) else []


def load_ratings(ratings_path: str) -> dict[str, str]:
    """key: video_key, value: 'baseline' | 'tie' | 'asr'"""
    if not ratings_path or not os.path.isfile(ratings_path):
        return {}
    out = {}
    with open(ratings_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                row = json.loads(s)
                k = row.get("video_key") or row.get("key")
                v = row.get("verdict")
                if k and v in ("baseline", "tie", "asr"):
                    out[k] = v
            except json.JSONDecodeError:
                continue
    return out


def save_rating(ratings_path: str, video_key: str, verdict: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(ratings_path)) or ".", exist_ok=True)
    # 先读已有，更新该 key，再重写（或追加）
    existing = {}
    if os.path.isfile(ratings_path):
        with open(ratings_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    row = json.loads(s)
                    k = row.get("video_key") or row.get("key")
                    if k:
                        existing[k] = row
                except json.JSONDecodeError:
                    pass
    existing[video_key] = {"video_key": video_key, "verdict": verdict}
    with open(ratings_path, "w", encoding="utf-8") as f:
        for row in existing.values():
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------- 页面 ----------
st.set_page_config(page_title="对话抽取对比", layout="wide")
st.title("对话抽取效果对比：基线 vs caption+ASR")

with st.sidebar:
    st.header("1. 文件路径")
    dataset = st.radio("数据集", ["单说话人", "多说话人"], horizontal=True)
    prefix = "single_speaker" if dataset == "单说话人" else "multi_speaker"

    base_dir = st.text_input(
        "数据目录（放 jsonl 的目录）",
        value="/inspire/ssd/project/video-generation/public/luoyinze/omni-eval-multitalk/new-data",
        help="例如 .../omni-eval-multitalk/new-data",
    )
    base_dir = (base_dir or "").strip()

    baseline_path = st.text_input(
        "基线结果 JSONL（仅 caption）",
        value=f"{prefix}_new_dialogues_baseline.jsonl" if base_dir else "",
        help="默认：single_speaker_new_dialogues_baseline 或 multi_speaker_new_dialogues_baseline",
    )
    if base_dir and baseline_path and not os.path.isabs(baseline_path):
        baseline_path = os.path.join(base_dir, baseline_path)

    asr_path = st.text_input(
        "ASR 版结果 JSONL（caption+ASR）",
        value=f"{prefix}_new_dialogues_asr.jsonl" if base_dir else "",
        help="默认：single_speaker_new_dialogues_asr 或 multi_speaker_new_dialogues_asr",
    )
    if base_dir and asr_path and not os.path.isabs(asr_path):
        asr_path = os.path.join(base_dir, asr_path)

    default_ratings = "comparison_ratings_single.jsonl" if dataset == "单说话人" else "comparison_ratings_multi.jsonl"
    ratings_path = st.text_input(
        "对比结果保存路径（每选一条会写入）",
        value=os.path.join(base_dir, default_ratings) if base_dir else default_ratings,
        help="建议放数据目录下",
    )
    if base_dir and ratings_path and not os.path.isabs(ratings_path):
        ratings_path = os.path.join(base_dir, ratings_path)

    if st.button("加载数据"):
        bl = load_jsonl(baseline_path)
        ar = load_jsonl(asr_path)
        # 按 video 对齐：用 baseline 的 key 去 asr 里找
        bl_by_key = {video_key(r): r for r in bl if video_key(r)}
        ar_by_key = {video_key(r): r for r in ar if video_key(r)}
        common_keys = [k for k in bl_by_key if k in ar_by_key]
        if not common_keys:
            st.error("两边没有能按 videos[0] 对齐的样本，请检查文件。")
        else:
            st.session_state["baseline_by_key"] = bl_by_key
            st.session_state["asr_by_key"] = ar_by_key
            st.session_state["common_keys"] = common_keys
            st.session_state["current_idx"] = 0
            st.success(f"已对齐 {len(common_keys)} 条，可开始对比。")

    st.header("2. 导航")
    keys = st.session_state.get("common_keys") or []
    n = len(keys)
    if n > 0:
        idx = st.number_input("当前索引（0 起）", min_value=0, max_value=max(0, n - 1), value=min(st.session_state.get("current_idx", 0), n - 1), step=1, key="nav_idx")
        st.session_state["current_idx"] = idx
        c1, c2 = st.columns(2)
        with c1:
            if st.button("上一条") and st.session_state["current_idx"] > 0:
                st.session_state["current_idx"] -= 1
                st.rerun()
        with c2:
            if st.button("下一条") and st.session_state["current_idx"] < n - 1:
                st.session_state["current_idx"] += 1
                st.rerun()
        st.caption(f"第 {st.session_state['current_idx'] + 1} / {n} 条")

# ---------- 主区 ----------
keys = st.session_state.get("common_keys") or []
if not keys:
    st.info("请在左侧填写基线 JSONL 和 ASR 版 JSONL 路径，点击「加载数据」。")
    st.stop()

# 防止切换数据集或刷新后 idx 越界
idx = st.session_state.get("current_idx", 0)
idx = max(0, min(idx, len(keys) - 1))
st.session_state["current_idx"] = idx
k = keys[idx]
bl_by_key = st.session_state["baseline_by_key"]
ar_by_key = st.session_state["asr_by_key"]
bl_row = bl_by_key[k]
ar_row = ar_by_key[k]

# 当前样本的 caption / asr（从任一边取）
caption = (bl_row.get("caption") or ar_row.get("caption") or "").strip()
asr = (bl_row.get("asr") or ar_row.get("asr") or "").strip()
videos = bl_row.get("videos") or ar_row.get("videos") or []

st.subheader("当前样本")

# 1. 视频
if videos and isinstance(videos[0], str) and os.path.isfile(videos[0].strip()):
    try:
        st.video(videos[0].strip())
    except Exception:
        st.caption(f"视频: {videos[0][:80]}...")
else:
    st.caption(f"视频: {videos[0][:80] if videos else '-'}...")

# 2. 对话抽取结果（紧贴视频下方，两列并排，保证可见）
st.subheader("对话抽取结果对比")
col_baseline, col_asr_col = st.columns(2)

def format_dialogues(dialogues: list) -> str:
    if not dialogues:
        return "（无）"
    lines = []
    for i, d in enumerate(dialogues, 1):
        s = d.get("speaker", "")
        c = (d.get("content") or "").strip()
        lines.append(f"{i}. **{s}**：{c}")
    return "\n\n".join(lines)

with col_baseline:
    st.markdown("**基线（仅 caption）**")
    dlg_bl = get_dialogues(bl_row)
    if bl_row.get("_dialogues_error"):
        st.warning(f"错误: {bl_row.get('_dialogues_error')}")
    st.markdown(format_dialogues(dlg_bl))

with col_asr_col:
    st.markdown("**ASR 版（caption + ASR）**")
    dlg_ar = get_dialogues(ar_row)
    if ar_row.get("_dialogues_error"):
        st.warning(f"错误: {ar_row.get('_dialogues_error')}")
    st.markdown(format_dialogues(dlg_ar))

# 3. ASR
st.subheader("ASR（原话转写）")
st.text_area("", value=asr[:4000] + ("..." if len(asr) > 4000 else ""), height=120, disabled=True, label_visibility="collapsed")

# 4. Caption
st.subheader("Caption（视频描述）")
st.text_area("", value=caption[:4000] + ("..." if len(caption) > 4000 else ""), height=180, disabled=True, label_visibility="collapsed")

st.divider()
st.subheader("你认为谁更好？")

ratings = load_ratings(ratings_path)
current_verdict = ratings.get(k)

c1, c2, c3 = st.columns(3)
with c1:
    if st.button("基线更好", use_container_width=True):
        save_rating(ratings_path, k, "baseline")
        st.success("已记录：基线更好")
        st.rerun()
with c2:
    if st.button("差不多", use_container_width=True):
        save_rating(ratings_path, k, "tie")
        st.success("已记录：差不多")
        st.rerun()
with c3:
    if st.button("ASR 版更好", type="primary", use_container_width=True):
        save_rating(ratings_path, k, "asr")
        st.success("已记录：ASR 版更好")
        st.rerun()

if current_verdict:
    st.caption(f"当前已选: {'基线更好' if current_verdict == 'baseline' else '差不多' if current_verdict == 'tie' else 'ASR 版更好'}")

# ---------- 统计 ----------
st.divider()
st.subheader("当前统计（基于已保存的对比结果）")
ratings_after = load_ratings(ratings_path)
n_baseline = sum(1 for v in ratings_after.values() if v == "baseline")
n_tie = sum(1 for v in ratings_after.values() if v == "tie")
n_asr = sum(1 for v in ratings_after.values() if v == "asr")
total = n_baseline + n_tie + n_asr
if total > 0:
    st.markdown(f"""
| 结论 | 条数 | 占比 |
|------|------|------|
| 基线更好 | {n_baseline} | {100 * n_baseline / total:.1f}% |
| 差不多 | {n_tie} | {100 * n_tie / total:.1f}% |
| ASR 版更好 | {n_asr} | {100 * n_asr / total:.1f}% |
| **已评总数** | **{total}** | 100% |
""")
    st.caption(f"结果已写入: {ratings_path}")
else:
    st.caption("尚未保存任何一条对比结果，评几条后这里会显示统计。")
