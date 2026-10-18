"""Throwaway helper: writes the final OI-5 gold-set draft with proper Vietnamese
diacritics in annotator_note (the earlier bash -c pass had to use ASCII-only notes).
Verdicts were assigned independently by reading mention text/definition/context only
-- never by reading the pipeline's own past ConceptAlignmentAgent cluster output.
"""

from __future__ import annotations

import json
from pathlib import Path

SELECTED_PATH = Path(
    r"C:/Users/daidu/AppData/Local/Temp/claude/C--Projects-vera/"
    r"a352a0ae-4c10-48f0-bc15-ce57d9949434/scratchpad/_selected_pairs.json"
)
OUTPUT_PATH = Path("app/evaluation/data/concept_alignment_gold_pairs.json")

LABELS = [
    ("SAME_CONCEPT", "Chỉ khác số ít/nhiều (LLMs vs LLM) — cùng 1 khái niệm."),
    ("SAME_CONCEPT", "RAG là tên riêng của chính khái niệm được mô tả ở mention_a — định nghĩa trùng khớp hoàn toàn."),
    ("SAME_CONCEPT", "Chỉ khác cách diễn đạt (thêm từ 'information') — cùng 1 task."),
    ("UNRELATED", "Precision và accuracy là 2 metric hình thức khác nhau (tỷ lệ relevant/retrieved vs độ đúng tổng quát) — không đồng nhất, không metric nào là subtype của metric kia theo định nghĩa đã cho."),
    ("SAME_CONCEPT", "Quantization (quá trình) vs quantization techniques (các kỹ thuật của quá trình đó) — định nghĩa mô tả cùng 1 khái niệm, chỉ khác số ít/nhiều."),
    ("A_SUBSUMES_B", "Qwen2.5-VL model là họ model tổng quát; Qwen2.5-VL-7B-Instruct là 1 checkpoint/instruct-variant cụ thể trong họ đó."),
    ("SAME_CONCEPT", "MRAG là viết tắt chính xác của Multimodal Retrieval-Augmented Generation (MRAG) — định nghĩa trùng khớp."),
    ("SAME_CONCEPT", "RAG systems là cách gọi khác của chính RAG — định nghĩa mô tả cùng phương pháp."),
    ("B_SUBSUMES_A", "latency (mention_b) là khái niệm tổng quát; inference latency (mention_a) là 1 subtype cụ thể (latency đo lúc inference)."),
    ("UNRELATED", "SFT model là artifact/model, supervised fine-tuning (SFT) là quá trình/kỹ thuật tạo ra artifact đó — khác loại khái niệm (object vs process), không phải SAME/SUBSUMES theo 4 nhãn đã định nghĩa."),
    ("UNRELATED", "QAT và Post-Training Quantization là 2 chiến lược quantization ngang hàng (sibling), khác thời điểm áp dụng (trong lúc train vs sau khi train) — không cái nào subsume cái còn lại."),
    ("SAME_CONCEPT", "Cùng 1 khái niệm, chỉ khác có/không ghi chú viết tắt (SFT)."),
    ("A_SUBSUMES_B", "traditional RAG là 1 biến thể cụ thể (chỉ dùng text, không multimodal) của RAG nói chung."),
    ("UNRELATED", "multi-turn conversations là bản thân task/tương tác; multi-turn dialogue context là dữ liệu ngữ cảnh đầu vào cho 1 task khác (next-turn prediction) — khác mức độ trừu tượng, không subsume nhau."),
    ("A_SUBSUMES_B", "fine-tuning là khái niệm tổng quát (bao gồm cả supervised, RL fine-tuning...); supervised fine-tuning là 1 subtype cụ thể."),
    ("UNRELATED", "single-turn performance (mức độ hiệu năng) và single-turn gains (độ cải thiện/delta) là 2 loại đo lường khác nhau dù cùng phạm vi single-turn."),
    ("UNRELATED", "Auto-regressive LLMs (phân loại theo cơ chế sinh) và instruction-tuned LLMs (phân loại theo cách huấn luyện) là 2 trục phân loại trực giao (orthogonal), không subsume nhau theo định nghĩa đã cho."),
    ("UNRELATED", "LLaMA-2 7B backbone và Llama-3B là 2 biến thể/kích thước khác nhau trong cùng họ LLaMA — sibling, không nói rõ là cùng concept hay subsume."),
    ("A_SUBSUMES_B", "semantic quality là metric tổng quát; base-model semantic quality là chính metric đó nhưng áp dụng riêng cho base model — 1 trường hợp cụ thể."),
    ("A_SUBSUMES_B", "financial Question-Answering (QA) là 1 subtype theo domain (tài chính) của QA tasks nói chung."),
    ("UNRELATED", "GLLM được định nghĩa là 1 framework LLM tổng quát riêng, không nói rõ là instance/subset của LLMs nói chung trong định nghĩa đã cho."),
    ("UNRELATED", "AQLM/QUIP# và GPTQ là 2 phương pháp PTQ ngang hàng (sibling methods), không subsume nhau."),
    ("A_SUBSUMES_B", "LoRA-adapted LLMs là 1 subtype cụ thể của LLMs (LLMs được fine-tune bằng LoRA)."),
    ("UNRELATED", "MobileNetV2 SSD và CenterNet MobileNetV2 FPN là 2 kiến trúc object-detection khác nhau (sibling), dù cùng dùng chung MobileNetV2 backbone."),
    ("UNRELATED", "YoloV5 320×320 with QAT (vision detection model) và quantized low-rank adaptation fine-tuning (LLM fine-tuning technique) khác domain hoàn toàn."),
    ("UNRELATED", "retrieval-aware evaluation là 1 phương pháp/hướng tiếp cận đánh giá; response accuracy là 1 metric cụ thể — khác loại khái niệm, không subsume rõ ràng."),
    ("UNRELATED", "multimodal information retrieval and generation và Multimodal video understanding là 2 task khác nhau (retrieval+generation vs understanding), không subsume nhau."),
    ("UNRELATED", "auxiliary loss functions (cơ chế loss) và auxiliary supervision signal (tín hiệu giám sát, không nhất thiết là loss) là 2 cơ chế khác nhau theo định nghĩa đã cho, không rõ subsume."),
    ("UNRELATED", "base and instruction-tuned models là 1 entity ghép (bao gồm cả 2 loại), không subsume sạch với pretrained models đơn lẻ — quá mơ hồ để gán SAME/SUBSUMES."),
    ("UNRELATED", "GPTVQ (phương pháp quantization) và Qwen2.5-VL-7B-Instruct (1 checkpoint VLM cụ thể) hoàn toàn khác nhau, không liên quan."),
]


def main() -> None:
    selected = json.loads(SELECTED_PATH.read_text(encoding="utf-8"))
    assert len(LABELS) == len(selected) == 30

    out = []
    for i, (item, (verdict, note)) in enumerate(zip(selected, LABELS), start=1):
        mention_a = {k: v for k, v in item["mention_a"].items() if k != "source_run"}
        mention_b = {k: v for k, v in item["mention_b"].items() if k != "source_run"}
        out.append(
            {
                "pair_id": f"P{i:02d}",
                "similarity": item["similarity"],
                "source_run": item["mention_a"]["source_run"],
                "mention_a": mention_a,
                "mention_b": mention_b,
                "gold_verdict": verdict,
                "annotator_note": note,
            }
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(out)} gold pairs to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
