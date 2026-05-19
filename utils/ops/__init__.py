"""
omni-eval-pipeline 数据处理算子集合
========================================
每个算子提供统一接口:
  - process_one(item) → item  （单条处理）
  - run(input, output, ...) → int （批量 JSONL 处理）

算子列表:
  EventExtractor      caption → events, n_events
  DialogExtractor     caption → dialogues, n_dialogues
  MTDExtractor        video_path → asr, mtd_transcription
  TalkEventExtractor  events → talk_events, talk_events_count
  MergeOperator       按 video_path 合并多个 JSONL 的字段
  CaptionAsrFixer     用 ASR 修正 caption 中 dialog 引用（纯本地）
  CaptionRefiner      ASR 替换 + GPT 润色 caption
"""

from .event_extractor import EventExtractor
from .dialog_extractor import DialogExtractor
from .mtd_extractor import MTDExtractor
from .talk_event_extractor import TalkEventExtractor
from .merge import MergeOperator
from .caption_asr_fixer import CaptionAsrFixer
from .caption_refiner import CaptionRefiner

__all__ = [
    "EventExtractor",
    "DialogExtractor",
    "MTDExtractor",
    "TalkEventExtractor",
    "MergeOperator",
    "CaptionAsrFixer",
    "CaptionRefiner",
]
