"""
仅用 pt.txt 对 ov3v2_filtered.jsonl 做覆盖筛除：
若某条 jsonl 记录的 videos 路径中包含 pt.txt 某行 .pt 前的内容，则删除该条记录。
比较时会对数字做规范化（如 220.0 与 220.00 视为相同），避免因小数位数不同漏删。
"""
import json
import re
from pathlib import Path
from typing import List, Set

# 数据目录（与 data 同级的 utlis 下运行，数据在 ../data）
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_pt_prefixes(pt_file: Path) -> Set[str]:
    """从 pt.txt 读取每一行，去掉末尾 .pt 和可选的 L1: 等前缀，返回前缀集合。"""
    prefixes: Set[str] = set()
    if not pt_file.is_file():
        print(f"[WARN] File not found: {pt_file}")
        return prefixes

    with pt_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # 可选：去掉行首 L1:、L2: 等
            if ":" in line and line[0].upper() == "L" and line[1:2].isdigit():
                idx = line.index(":")
                line = line[idx + 1 :].strip()
            if line.endswith(".pt"):
                line = line[: -len(".pt")]
            prefixes.add(line)

    print(f"[INFO] Loaded {len(prefixes)} unique prefixes from pt.txt")
    return prefixes


def _normalize_numeric(s: str) -> str:
    """把字符串里的数字统一成规范形式（如 220.0 与 220.00 一致），便于覆盖比较。"""
    def replace_num(m):
        try:
            return str(float(m.group(0)))
        except ValueError:
            return m.group(0)
    return re.sub(r"\d+\.?\d*", replace_num, s)


def record_covered_by_prefixes(video_paths: List[str], prefixes: Set[str]) -> bool:
    """若任意 video 路径包含任意 txt 前缀（含数字规范化），返回 True（该条应删除）。"""
    if not prefixes:
        return False
    for vp in video_paths:
        vp_norm = _normalize_numeric(vp)
        for pref in prefixes:
            if not pref:
                continue
            # 精确子串 或 数字规范化后子串，都算被覆盖
            if pref in vp:
                return True
            if _normalize_numeric(pref) in vp_norm:
                return True
    return False


def main() -> None:
    pt_file = DATA_DIR / "pt.txt"
    input_jsonl = DATA_DIR / "ov3v2_filtered.jsonl"
    output_jsonl = DATA_DIR / "ov3v2_filtered_by_pt.jsonl"

    prefixes = load_pt_prefixes(pt_file)
    kept = 0
    removed = 0
    total = 0

    with input_jsonl.open("r", encoding="utf-8") as fin, output_jsonl.open(
        "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                fout.write(line + "\n")
                kept += 1
                continue

            videos_value = obj.get("videos")
            if isinstance(videos_value, str):
                video_paths = [videos_value]
            elif isinstance(videos_value, (list, tuple)):
                video_paths = [str(v) for v in videos_value]
            else:
                video_paths = []

            if video_paths and record_covered_by_prefixes(video_paths, prefixes):
                removed += 1
                continue

            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
            kept += 1

    print(f"[INFO] Total: {total}, Removed: {removed}, Kept: {kept}")
    print(f"[INFO] Output: {output_jsonl}")


if __name__ == "__main__":
    main()
