import json

# ========= 输入 =========
dialog_file = "/inspire/ssd/project/video-generation/public/luoyinze/omni-eval-multitalk/data/ov3v2_filtered_video_exists-mtd-refined-pred_dialogues_tmp.json"
event_file = "/inspire/ssd/project/video-generation/public/luoyinze/omni-eval-multitalk/data/ov3v2_filtered_video_exists-mtd-refined-pred_events_tmp.jsonl"

# ========= 输出 =========
output_file = "/inspire/ssd/project/video-generation/public/luoyinze/omni-eval-multitalk/data/ov3v2_filtered_video_exists-mtd-refined-final.jsonl"


# =====================================
# 1️⃣ 读取 dialogues -> 建立索引
# =====================================

dialog_map = {}

with open(dialog_file, "r", encoding="utf-8") as f:
    for line in f:
        data = json.loads(line)

        if "videos" not in data or not data["videos"]:
            continue

        video = data["videos"][0]

        dialog_map[video] = data

print("dialogues loaded:", len(dialog_map))


# =====================================
# 2️⃣ merge
# =====================================

merged_count = 0

with open(event_file, "r", encoding="utf-8") as fin, \
     open(output_file, "w", encoding="utf-8") as fout:

    for line in fin:
        event_data = json.loads(line)

        if "videos" not in event_data or not event_data["videos"]:
            continue

        video = event_data["videos"][0]

        if video not in dialog_map:
            continue

        dialog_data = dialog_map[video]

        # ========= 合并 =========
        merged = {}

        # --- 先放 dialogue ---
        merged.update(dialog_data)

        # --- 再 merge event ---
        for k, v in event_data.items():

            # 不冲突直接加入
            if k not in merged:
                merged[k] = v

            # 冲突 -> 保留两个版本
            else:
                if merged[k] != v:
                    merged[f"dialog_{k}"] = merged[k]
                    merged[f"event_{k}"] = v

        # ========= 必须同时包含 =========
        if "events" not in merged:
            continue

        if "dialogues" not in merged:
            continue

        fout.write(json.dumps(merged, ensure_ascii=False) + "\n")
        merged_count += 1


print("merged:", merged_count)
