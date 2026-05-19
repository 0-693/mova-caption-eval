import json
from pathlib import Path
from typing import Iterable, List, Set, Union


BASE_DIR = Path(__file__).resolve().parent


def load_prefixes(files: Iterable[Union[str, Path]]) -> Set[str]:
    """
    读取若干 txt 文件，返回去掉结尾 .pt 之后的前缀集合。
    """
    prefixes: Set[str] = set()
    files = [Path(f) for f in files]

    for file_path in files:
        if not file_path.is_file():
            print(f"[WARN] Prefix file not found, skipping: {file_path}")
            continue

        with file_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line.endswith(".pt"):
                    line = line[: -len(".pt")]
                prefixes.add(line)

    print(f"[INFO] Loaded {len(prefixes)} unique prefixes from {len(files)} files.")
    return prefixes


def record_matches_prefixes(video_paths: List[str], prefixes: Set[str]) -> bool:
    """
    用 txt 中 .pt 前的内容去匹配 jsonl：若 jsonl 某条记录的 videos 路径里
    包含 txt 某行 .pt 前的内容，则视为被覆盖，返回 True（该条记录应删除）。
    """
    if not prefixes:
        return False

    for vp in video_paths:
        for pref in prefixes:
            if pref and pref in vp:
                return True
    return False


def normalize_videos_field(videos_value) -> List[str]:
    """
    把 videos 字段统一转成字符串列表。
    支持：
      - 单个字符串
      - 字符串列表 / 元组
    其它类型则返回空列表（不做过滤）。
    """
    if isinstance(videos_value, str):
        return [videos_value]
    if isinstance(videos_value, (list, tuple)):
        return [str(v) for v in videos_value]
    return []


def filter_jsonl(
    input_jsonl: Union[str, Path],
    output_jsonl: Union[str, Path],
    prefix_files: Iterable[Union[str, Path]],
) -> None:
    """
    读取 input_jsonl，基于 prefix_files 中的前缀过滤，写入 output_jsonl。
    """
    input_path = Path(input_jsonl)
    output_path = Path(output_jsonl)

    prefixes = load_prefixes(prefix_files)

    kept = 0
    removed = 0
    total = 0

    with input_path.open("r", encoding="utf-8") as fin, output_path.open(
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
                # 如果这一行 json 有问题，就原样保留，避免误删
                fout.write(line + "\n")
                kept += 1
                continue

            videos_value = obj.get("videos")
            video_paths = normalize_videos_field(videos_value)

            # 如果任意视频路径被任意前缀“覆盖”（前缀是子串），则丢弃该条记录
            if video_paths and record_matches_prefixes(video_paths, prefixes):
                removed += 1
                continue

            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
            kept += 1

    print(f"[INFO] Finished filtering.")
    print(f"[INFO] Total records:   {total}")
    print(f"[INFO] Removed records: {removed}")
    print(f"[INFO] Kept records:    {kept}")
    print(f"[INFO] Output written to: {output_path}")


if __name__ == "__main__":
    # 根据你当前的数据路径默认配置
    # 注意这里必须是 Path 类型，不能是纯字符串，否则 data_dir / "xxx" 会报 TypeError
    data_dir = Path("/inspire/ssd/project/video-generation/public/luoyinze/omni-eval-multitalk/data")

    input_file = data_dir / "ov3v2_cleaned.jsonl"
    output_file = data_dir / "ov3v2_filtered.jsonl"

    prefix_txt_files = [
        data_dir / "pt.txt",
        data_dir / "static_null_cartoon.txt",
        data_dir / "static_null_chinese_drama.txt",
    ]

    filter_jsonl(input_file, output_file, prefix_txt_files)