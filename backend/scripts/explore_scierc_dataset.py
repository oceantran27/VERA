#!/usr/bin/env python3
"""
Exploratory Data Analysis (EDA) & Statistics Script for SciERC (SciBERT NER Dataset)
Dataset: SciERC (Luan et al., EMNLP 2018) via HuggingFace Hub.
6 Entity Types: Task, Method, Metric, Material, OtherScientificTerm, Generic.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import httpx

# URLs for dataset splits on HuggingFace Hub
HF_BASE_URL = "https://huggingface.co/datasets/sthoran/scierc_processed_data/raw/main"
SPLIT_FILES = {
    "train": "train.json",
    "dev": "dev.json",
    "test": "test.json",
}

EXPECTED_COUNTS = {
    "train": 350,
    "dev": 50,
    "test": 100,
}

ENTITY_LABELS = [
    "Task",
    "Method",
    "Metric",
    "Material",
    "OtherScientificTerm",
    "Generic",
]


def get_data_dir() -> Path:
    base_dir = Path(__file__).resolve().parent.parent
    data_dir = base_dir / "data" / "scierc"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def get_reports_dir() -> Path:
    base_dir = Path(__file__).resolve().parent.parent
    reports_dir = base_dir / "logs" / "analysis_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    return reports_dir


def download_dataset_if_needed(data_dir: Path) -> dict[str, Path]:
    """Download SciERC splits from HuggingFace if not already cached locally."""
    paths: dict[str, Path] = {}
    for split, filename in SPLIT_FILES.items():
        file_path = data_dir / filename
        paths[split] = file_path
        if file_path.exists() and file_path.stat().st_size > 0:
            print(f"[CACHE] Found local {split} split at {file_path}")
            continue

        url = f"{HF_BASE_URL}/{filename}"
        print(f"[DOWNLOAD] Downloading {split} split from {url} ...")
        response = httpx.get(url, follow_redirects=True, timeout=30.0)
        if response.status_code != 200:
            raise RuntimeError(
                f"Failed to download {split} from {url} (HTTP status: {response.status_code})"
            )
        file_path.write_text(response.text, encoding="utf-8")
        print(f"[SAVED] Saved {split} split to {file_path} ({len(response.text.splitlines())} docs)")
    return paths


def load_scierc_jsonl(file_path: Path) -> list[dict[str, Any]]:
    """Parse SciERC JSONL file."""
    records = []
    with file_path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                records.append(record)
            except json.JSONDecodeError as exc:
                print(f"[WARNING] Skipping invalid JSON line {line_num} in {file_path}: {exc}")
    return records


def analyze_corpus_metrics(splits_data: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Analyze basic corpus metadata (abstracts, sentences, tokens, vocab)."""
    stats: dict[str, Any] = {"splits": {}, "total": {}}

    all_tokens_vocab = set()
    total_docs = 0
    total_sentences = 0
    total_tokens = 0
    all_doc_sent_lens = []
    all_doc_token_lens = []
    all_sent_token_lens = []

    for split_name, docs in splits_data.items():
        split_vocab = set()
        split_sentences = 0
        split_tokens = 0
        doc_sent_lens = []
        doc_token_lens = []
        sent_token_lens = []

        for doc in docs:
            sentences: list[list[str]] = doc.get("sentences", [])
            doc_sent_count = len(sentences)
            doc_sent_lens.append(doc_sent_count)
            split_sentences += doc_sent_count

            doc_tok_count = 0
            for sent in sentences:
                s_len = len(sent)
                sent_token_lens.append(s_len)
                doc_tok_count += s_len
                for tok in sent:
                    norm_tok = tok.lower()
                    split_vocab.add(norm_tok)
                    all_tokens_vocab.add(norm_tok)

            doc_token_lens.append(doc_tok_count)
            split_tokens += doc_tok_count

        total_docs += len(docs)
        total_sentences += split_sentences
        total_tokens += split_tokens
        all_doc_sent_lens.extend(doc_sent_lens)
        all_doc_token_lens.extend(doc_token_lens)
        all_sent_token_lens.extend(sent_token_lens)

        stats["splits"][split_name] = {
            "num_docs": len(docs),
            "num_sentences": split_sentences,
            "num_tokens": split_tokens,
            "vocab_size": len(split_vocab),
            "avg_sentences_per_doc": round(statistics.mean(doc_sent_lens), 2) if doc_sent_lens else 0,
            "avg_tokens_per_doc": round(statistics.mean(doc_token_lens), 2) if doc_token_lens else 0,
            "avg_tokens_per_sentence": round(statistics.mean(sent_token_lens), 2) if sent_token_lens else 0,
            "min_tokens_per_doc": min(doc_token_lens) if doc_token_lens else 0,
            "max_tokens_per_doc": max(doc_token_lens) if doc_token_lens else 0,
            "std_tokens_per_doc": round(statistics.stdev(doc_token_lens), 2) if len(doc_token_lens) > 1 else 0,
        }

    stats["total"] = {
        "num_docs": total_docs,
        "num_sentences": total_sentences,
        "num_tokens": total_tokens,
        "vocab_size": len(all_tokens_vocab),
        "avg_sentences_per_doc": round(statistics.mean(all_doc_sent_lens), 2) if all_doc_sent_lens else 0,
        "avg_tokens_per_doc": round(statistics.mean(all_doc_token_lens), 2) if all_doc_token_lens else 0,
        "avg_tokens_per_sentence": round(statistics.mean(all_sent_token_lens), 2) if all_sent_token_lens else 0,
        "min_tokens_per_doc": min(all_doc_token_lens) if all_doc_token_lens else 0,
        "max_tokens_per_doc": max(all_doc_token_lens) if all_doc_token_lens else 0,
        "std_tokens_per_doc": round(statistics.stdev(all_doc_token_lens), 2) if len(all_doc_token_lens) > 1 else 0,
    }
    return stats


def analyze_ner_metrics(splits_data: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Analyze NER entity counts, label distributions, span lengths, density, and overlaps."""
    stats: dict[str, Any] = {
        "label_counts_by_split": {},
        "total_label_counts": Counter(),
        "span_lengths_by_label": defaultdict(list),
        "all_span_lengths": [],
        "entities_per_doc": defaultdict(list),
        "entities_per_sent": defaultdict(list),
        "token_coverage_by_split": {},
        "top_entities_by_label": defaultdict(Counter),
        "nested_entities_count": 0,
        "nested_entities_by_split": {},
    }

    total_entity_tokens_all = 0
    total_tokens_all = 0

    for split_name, docs in splits_data.items():
        label_counter = Counter()
        split_entity_tokens = 0
        split_total_tokens = 0
        split_nested_count = 0

        for doc in docs:
            # Flatten document tokens to reconstruct entity text
            flat_tokens = [tok for sent in doc.get("sentences", []) for tok in sent]
            doc_tok_len = len(flat_tokens)
            split_total_tokens += doc_tok_len

            doc_entities: list[tuple[int, int, str, str]] = []
            doc_entity_token_indices = set()

            sentences_ner = doc.get("ner", [])
            for sent_idx, sent_entities in enumerate(sentences_ner):
                sent_len_ent = len(sent_entities)
                stats["entities_per_sent"][split_name].append(sent_len_ent)
                for ent in sent_entities:
                    start_tok, end_tok, label = ent[0], ent[1], ent[2]
                    span_len = end_tok - start_tok + 1
                    ent_text = " ".join(flat_tokens[start_tok : end_tok + 1]) if end_tok < doc_tok_len else ""

                    label_counter[label] += 1
                    stats["total_label_counts"][label] += 1
                    stats["span_lengths_by_label"][label].append(span_len)
                    stats["all_span_lengths"].append(span_len)
                    if ent_text:
                        stats["top_entities_by_label"][label][ent_text.lower()] += 1

                    for idx in range(start_tok, end_tok + 1):
                        doc_entity_token_indices.add(idx)

                    doc_entities.append((start_tok, end_tok, label, ent_text))

            stats["entities_per_doc"][split_name].append(len(doc_entities))
            split_entity_tokens += len(doc_entity_token_indices)

            # Check for nested/overlapping entities
            for i, ent_a in enumerate(doc_entities):
                for j, ent_b in enumerate(doc_entities[i + 1 :], start=i + 1):
                    # Strict containment: ent_a contains ent_b or vice versa
                    if (ent_a[0] <= ent_b[0] and ent_a[1] >= ent_b[1] and (ent_a[0] != ent_b[0] or ent_a[1] != ent_b[1])) or \
                       (ent_b[0] <= ent_a[0] and ent_b[1] >= ent_a[1] and (ent_b[0] != ent_a[0] or ent_b[1] != ent_a[1])):
                        split_nested_count += 1

        stats["label_counts_by_split"][split_name] = dict(label_counter)
        stats["nested_entities_by_split"][split_name] = split_nested_count
        stats["nested_entities_count"] += split_nested_count

        cov_ratio = (split_entity_tokens / split_total_tokens) if split_total_tokens > 0 else 0
        stats["token_coverage_by_split"][split_name] = {
            "entity_tokens": split_entity_tokens,
            "total_tokens": split_total_tokens,
            "coverage_pct": round(cov_ratio * 100, 2),
        }
        total_entity_tokens_all += split_entity_tokens
        total_tokens_all += split_total_tokens

    cov_ratio_total = (total_entity_tokens_all / total_tokens_all) if total_tokens_all > 0 else 0
    stats["token_coverage_total"] = {
        "entity_tokens": total_entity_tokens_all,
        "total_tokens": total_tokens_all,
        "coverage_pct": round(cov_ratio_total * 100, 2),
    }

    return stats


def analyze_relations_and_coref(splits_data: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Analyze relation extraction and coreference cluster metrics in SciERC."""
    stats: dict[str, Any] = {
        "relation_counts_by_split": {},
        "total_relation_counts": Counter(),
        "coref_clusters_by_split": {},
        "total_coref_clusters": 0,
        "cluster_sizes": [],
    }

    for split_name, docs in splits_data.items():
        rel_counter = Counter()
        split_clusters = 0

        for doc in docs:
            sentences_relations = doc.get("relations", [])
            for sent_rels in sentences_relations:
                for rel in sent_rels:
                    rel_label = rel[4]
                    rel_counter[rel_label] += 1
                    stats["total_relation_counts"][rel_label] += 1

            doc_clusters = doc.get("clusters", [])
            split_clusters += len(doc_clusters)
            for cluster in doc_clusters:
                stats["cluster_sizes"].append(len(cluster))

        stats["relation_counts_by_split"][split_name] = dict(rel_counter)
        stats["coref_clusters_by_split"][split_name] = split_clusters
        stats["total_coref_clusters"] += split_clusters

    return stats


def generate_console_and_markdown_reports(
    corpus_stats: dict[str, Any],
    ner_stats: dict[str, Any],
    rel_stats: dict[str, Any],
) -> str:
    """Generate Markdown format analysis report."""
    total_entities = sum(ner_stats["total_label_counts"].values())
    total_relations = sum(rel_stats["total_relation_counts"].values())

    lines = []
    lines.append("# Báo cáo Thống kê & Khám phá Dữ liệu SciERC (SciBERT NER Corpus)")
    lines.append("")
    lines.append("> **Dataset**: SciERC (Luan et al., EMNLP 2018) via HuggingFace Hub")
    lines.append("> **Mục đích**: Cung cấp số liệu định lượng phục vụ việc huấn luyện & đánh giá mô hình Fine-tuned NER (SciBERT)")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Tổng quan Phân bố Corpus & Độ dài Văn bản")
    lines.append("")
    lines.append("| Split | Số Abstracts | Số Câu | Tổng Tokens | Vocab Size | TB Câu/Doc | TB Tokens/Doc | TB Tokens/Câu | Min..Max Tokens |")
    lines.append("|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")

    for split in ["train", "dev", "test"]:
        s = corpus_stats["splits"][split]
        lines.append(
            f"| **{split}** | {s['num_docs']} | {s['num_sentences']} | {s['num_tokens']:,} | "
            f"{s['vocab_size']:,} | {s['avg_sentences_per_doc']} | {s['avg_tokens_per_doc']} | "
            f"{s['avg_tokens_per_sentence']} | {s['min_tokens_per_doc']} .. {s['max_tokens_per_doc']} |"
        )
    t = corpus_stats["total"]
    lines.append(
        f"| **TOTAL** | **{t['num_docs']}** | **{t['num_sentences']}** | **{t['num_tokens']:,}** | "
        f"**{t['vocab_size']:,}** | **{t['avg_sentences_per_doc']}** | **{t['avg_tokens_per_doc']}** | "
        f"**{t['avg_tokens_per_sentence']}** | **{t['min_tokens_per_doc']} .. {t['max_tokens_per_doc']}** |"
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 2. Thống kê Phân bố 6 Nhãn Thực thể Khoa học (SciERC NER 6-way)")
    lines.append("")
    lines.append(f"**Tổng số thực thể ghi nhận**: **{total_entities:,}** mentions.")
    lines.append("")
    lines.append("| Entity Label | Train | Dev | Test | Total | Tỷ lệ (%) | TB Span Length (Tokens) | Top Examples |")
    lines.append("|---|:---:|:---:|:---:|:---:|:---:|:---:|---|")

    for label in ENTITY_LABELS:
        cnt_train = ner_stats["label_counts_by_split"]["train"].get(label, 0)
        cnt_dev = ner_stats["label_counts_by_split"]["dev"].get(label, 0)
        cnt_test = ner_stats["label_counts_by_split"]["test"].get(label, 0)
        cnt_total = ner_stats["total_label_counts"].get(label, 0)
        pct = (cnt_total / total_entities * 100) if total_entities > 0 else 0

        span_lens = ner_stats["span_lengths_by_label"].get(label, [])
        avg_span = round(statistics.mean(span_lens), 2) if span_lens else 0

        top_examples = [item[0] for item in ner_stats["top_entities_by_label"][label].most_common(3)]
        top_examples_str = ", ".join(f"`{e}`" for e in top_examples) if top_examples else "-"

        lines.append(
            f"| **{label}** | {cnt_train:,} | {cnt_dev:,} | {cnt_test:,} | **{cnt_total:,}** | **{pct:.2f}%** | {avg_span} | {top_examples_str} |"
        )
    lines.append(
        f"| **TỔNG CỘNG** | **{sum(ner_stats['label_counts_by_split']['train'].values()):,}** | "
        f"**{sum(ner_stats['label_counts_by_split']['dev'].values()):,}** | "
        f"**{sum(ner_stats['label_counts_by_split']['test'].values()):,}** | "
        f"**{total_entities:,}** | **100.0%** | **{statistics.mean(ner_stats['all_span_lengths']):.2f}** | - |"
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 3. Phân tích Độ dài & Mật độ Thực thể (Span & Density Analysis)")
    lines.append("")

    # Span length distribution
    span_len_counts = Counter(ner_stats["all_span_lengths"])
    len_1 = span_len_counts.get(1, 0)
    len_2 = span_len_counts.get(2, 0)
    len_3 = span_len_counts.get(3, 0)
    len_4_plus = sum(cnt for l, cnt in span_len_counts.items() if l >= 4)

    lines.append("### A. Phân bố Độ dài Span (Word Tokens per Entity)")
    lines.append("")
    lines.append("| Độ dài Span | Số lượng Entity | Tỷ lệ (%) |")
    lines.append("|---|:---:|:---:|")
    lines.append(f"| 1 token | {len_1:,} | {len_1 / total_entities * 100:.2f}% |")
    lines.append(f"| 2 tokens | {len_2:,} | {len_2 / total_entities * 100:.2f}% |")
    lines.append(f"| 3 tokens | {len_3:,} | {len_3 / total_entities * 100:.2f}% |")
    lines.append(f"| $\\ge 4$ tokens | {len_4_plus:,} | {len_4_plus / total_entities * 100:.2f}% |")
    lines.append("")

    # Density & Coverage
    lines.append("### B. Mật độ & Độ bao phủ Token (Entity Density & Token Coverage)")
    lines.append("")
    lines.append("| Split | TB Entities / Abstract | TB Entities / Câu | Entity Tokens | Total Tokens | Tỷ lệ Token thuộc Entity (%) |")
    lines.append("|---|:---:|:---:|:---:|:---:|:---:|")
    for split in ["train", "dev", "test"]:
        cov = ner_stats["token_coverage_by_split"][split]
        avg_doc_ent = round(statistics.mean(ner_stats["entities_per_doc"][split]), 2)
        avg_sent_ent = round(statistics.mean(ner_stats["entities_per_sent"][split]), 2)
        lines.append(
            f"| **{split}** | {avg_doc_ent} | {avg_sent_ent} | {cov['entity_tokens']:,} | {cov['total_tokens']:,} | **{cov['coverage_pct']}%** |"
        )
    cov_all = ner_stats["token_coverage_total"]
    all_doc_ent = [e for sub in ner_stats["entities_per_doc"].values() for e in sub]
    all_sent_ent = [e for sub in ner_stats["entities_per_sent"].values() for e in sub]
    lines.append(
        f"| **TOTAL** | **{statistics.mean(all_doc_ent):.2f}** | **{statistics.mean(all_sent_ent):.2f}** | "
        f"**{cov_all['entity_tokens']:,}** | **{cov_all['total_tokens']:,}** | **{cov_all['coverage_pct']}%** |"
    )
    lines.append("")
    lines.append(f"> [!NOTE]\n> **Thực thể lồng nhau (Nested/Overlapping Spans)**: Phát hiện **{ner_stats['nested_entities_count']}** cặp thực thể lồng nhau trong corpus (Train: {ner_stats['nested_entities_by_split']['train']}, Dev: {ner_stats['nested_entities_by_split']['dev']}, Test: {ner_stats['nested_entities_by_split']['test']}). Tỷ lệ này là bình thường trong SciERC do các cấu trúc ngữ nghĩa phức hợp (vd: [Task [Material text] classification]).")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 4. Thống kê Quan hệ (Relations) & Đồng tham chiếu (Coreference)")
    lines.append("")
    lines.append(f"**Tổng số quan hệ khoa học**: **{total_relations:,}** quan hệ | **Tổng số cụm Coreference**: **{rel_stats['total_coref_clusters']:,}** cụm.")
    lines.append("")
    lines.append("| Quan hệ (Relation Type) | Train | Dev | Test | Total | Tỷ lệ (%) |")
    lines.append("|---|:---:|:---:|:---:|:---:|:---:|")

    for rel_label, total_cnt in rel_stats["total_relation_counts"].most_common():
        cnt_train = rel_stats["relation_counts_by_split"]["train"].get(rel_label, 0)
        cnt_dev = rel_stats["relation_counts_by_split"]["dev"].get(rel_label, 0)
        cnt_test = rel_stats["relation_counts_by_split"]["test"].get(rel_label, 0)
        pct = total_cnt / total_relations * 100 if total_relations > 0 else 0
        lines.append(f"| **{rel_label}** | {cnt_train:,} | {cnt_dev:,} | {cnt_test:,} | **{total_cnt:,}** | **{pct:.2f}%** |")
    lines.append("")

    return "\n".join(lines)


def main() -> None:
    print("=" * 80)
    print("  SCIERC (SCIBERT NER) DATASET EXPLORATION & STATISTICAL ANALYSIS  ")
    print("=" * 80)

    data_dir = get_data_dir()
    reports_dir = get_reports_dir()

    # Step 1: Download / Cache dataset
    split_paths = download_dataset_if_needed(data_dir)

    # Step 2: Load splits
    splits_data: dict[str, list[dict[str, Any]]] = {}
    for split_name, path in split_paths.items():
        data = load_scierc_jsonl(path)
        splits_data[split_name] = data
        expected = EXPECTED_COUNTS[split_name]
        print(f"[LOADED] Split '{split_name}': {len(data)} documents (Expected: {expected})")
        if len(data) != expected:
            print(f"[WARNING] Document count mismatch for {split_name}: {len(data)} != {expected}")

    # Step 3: Compute metrics
    print("\n[COMPUTING] Analyzing corpus, token lengths, vocabulary...")
    corpus_stats = analyze_corpus_metrics(splits_data)

    print("[COMPUTING] Analyzing 6-way NER labels, span lengths, density...")
    ner_stats = analyze_ner_metrics(splits_data)

    print("[COMPUTING] Analyzing relations and coreference clusters...")
    rel_stats = analyze_relations_and_coref(splits_data)

    # Step 4: Generate reports
    md_report = generate_console_and_markdown_reports(corpus_stats, ner_stats, rel_stats)

    report_path = reports_dir / "scierc_dataset_eda_report.md"
    report_path.write_text(md_report, encoding="utf-8")
    print(f"\n[REPORT SAVED] Markdown analysis report saved to: {report_path}")

    # JSON export summary
    json_summary = {
        "dataset_name": "SciERC",
        "reference": "Luan et al., EMNLP 2018",
        "corpus_statistics": corpus_stats,
        "ner_statistics": {
            "total_entities": sum(ner_stats["total_label_counts"].values()),
            "total_label_counts": dict(ner_stats["total_label_counts"]),
            "label_counts_by_split": ner_stats["label_counts_by_split"],
            "span_length_averages": {
                label: round(statistics.mean(lens), 2) if lens else 0
                for label, lens in ner_stats["span_lengths_by_label"].items()
            },
            "token_coverage_by_split": ner_stats["token_coverage_by_split"],
            "token_coverage_total": ner_stats["token_coverage_total"],
            "nested_entities_count": ner_stats["nested_entities_count"],
            "nested_entities_by_split": ner_stats["nested_entities_by_split"],
            "top_entity_strings": {
                label: dict(ner_stats["top_entities_by_label"][label].most_common(5))
                for label in ENTITY_LABELS
            },
        },
        "relation_statistics": {
            "total_relations": sum(rel_stats["total_relation_counts"].values()),
            "total_relation_counts": dict(rel_stats["total_relation_counts"]),
            "relation_counts_by_split": rel_stats["relation_counts_by_split"],
            "total_coref_clusters": rel_stats["total_coref_clusters"],
            "coref_clusters_by_split": rel_stats["coref_clusters_by_split"],
            "avg_cluster_size": round(statistics.mean(rel_stats["cluster_sizes"]), 2) if rel_stats["cluster_sizes"] else 0,
        },
    }

    json_path = reports_dir / "scierc_dataset_summary.json"
    json_path.write_text(json.dumps(json_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[JSON SAVED] JSON summary exported to: {json_path}")

    # Step 5: Print Summary table to console
    print("\n" + "=" * 80)
    print("  QUICK SUMMARY: SCIERC 6-WAY NER LABEL DISTRIBUTION  ")
    print("=" * 80)
    total_ent = sum(ner_stats["total_label_counts"].values())
    print(f"{'Entity Label':<22} | {'Train':<7} | {'Dev':<5} | {'Test':<5} | {'Total':<7} | {'Pct (%)':<7} | {'Avg Span':<8}")
    print("-" * 75)
    for label in ENTITY_LABELS:
        tr = ner_stats["label_counts_by_split"]["train"].get(label, 0)
        dv = ner_stats["label_counts_by_split"]["dev"].get(label, 0)
        ts = ner_stats["label_counts_by_split"]["test"].get(label, 0)
        tot = ner_stats["total_label_counts"].get(label, 0)
        pct = (tot / total_ent * 100) if total_ent > 0 else 0
        avg_l = round(statistics.mean(ner_stats["span_lengths_by_label"][label]), 2)
        print(f"{label:<22} | {tr:<7,} | {dv:<5,} | {ts:<5,} | {tot:<7,} | {pct:>6.2f}% | {avg_l:>7.2f}")
    print("-" * 75)
    print(f"{'TOTAL':<22} | {sum(ner_stats['label_counts_by_split']['train'].values()):<7,} | {sum(ner_stats['label_counts_by_split']['dev'].values()):<5,} | {sum(ner_stats['label_counts_by_split']['test'].values()):<5,} | {total_ent:<7,} | {'100.00%':>7} | {statistics.mean(ner_stats['all_span_lengths']):>7.2f}")
    print("=" * 80)


if __name__ == "__main__":
    main()
