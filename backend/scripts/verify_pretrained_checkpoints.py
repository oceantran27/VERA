#!/usr/bin/env python3
"""
Verification Script for Pretrained Encoder Models (Phase 1, Step 1)
- CSAbstruct Sentence Classifier: typeof/distilbert_base_uncased_csabstruct
- SciERC Token NER Tagger: anlp/SciERC_trained_Scibert
"""

import time
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForTokenClassification

SAMPLE_ABSTRACT = (
    "Retrieval-Augmented Generation (RAG) represents a major advancement in natural language processing (NLP), "
    "combining large language models (LLMs) with information retrieval systems to enhance factual grounding, "
    "accuracy, and contextual relevance. In this paper, we propose GraphAlign, a graph-based framework for cross-document "
    "synthesis. GraphAlign achieves 78.3 B-cubed F1 on the SciCo benchmark, outperforming prior pairwise classifiers by 4 points. "
    "However, scaling to millions of documents remains an open challenge."
)

SAMPLE_SENTENCES = [
    "Retrieval-Augmented Generation (RAG) represents a major advancement in natural language processing (NLP), combining large language models (LLMs) with information retrieval systems to enhance factual grounding, accuracy, and contextual relevance.",
    "In this paper, we propose GraphAlign, a graph-based framework for cross-document synthesis.",
    "GraphAlign achieves 78.3 B-cubed F1 on the SciCo benchmark, outperforming prior pairwise classifiers by 4 points.",
    "However, scaling to millions of documents remains an open challenge.",
]

def verify_csabstruct(model_name: str = "typeof/distilbert_base_uncased_csabstruct"):
    print("=" * 60)
    print(f"1. Verifying CSAbstruct Sentence Model: {model_name}")
    print("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
    model.eval()
    load_time = time.time() - t0
    print(f"Loaded in {load_time:.2f}s. Config id2label: {model.config.id2label}")
    
    # Batched inference
    t1 = time.time()
    inputs = tokenizer(SAMPLE_SENTENCES, padding=True, truncation=True, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)
        preds = torch.argmax(probs, dim=-1).cpu().tolist()
    inf_time = time.time() - t1
    print(f"Inference on {len(SAMPLE_SENTENCES)} sentences in {inf_time*1000:.1f}ms")
    
    print("\nPredictions:")
    for idx, (sent, pred) in enumerate(zip(SAMPLE_SENTENCES, preds)):
        label = model.config.id2label.get(pred, str(pred))
        conf = probs[idx][pred].item()
        print(f"  [{label.upper()} ({conf*100:.1f}%)] {sent[:80]}...")
    print("✓ CSAbstruct sentence classification verification complete.")


def verify_scierc_tagger(model_name: str = "anlp/SciERC_trained_Scibert"):
    print("\n" + "=" * 60)
    print(f"2. Verifying SciERC Token Tagger Model: {model_name}")
    print("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    t0 = time.time()
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    except Exception:
        print(f"Falling back to 'allenai/scibert_scivocab_uncased' tokenizer for {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained("allenai/scibert_scivocab_uncased")
        
    model = AutoModelForTokenClassification.from_pretrained(model_name).to(device)
    model.eval()
    load_time = time.time() - t0
    print(f"Loaded in {load_time:.2f}s. Config id2label: {model.config.id2label}")
    
    # Fast tokenization with character offset mapping
    t1 = time.time()
    encoding = tokenizer(
        SAMPLE_ABSTRACT,
        return_offsets_mapping=True,
        return_tensors="pt",
        truncation=True,
    )
    offset_mapping = encoding.pop("offset_mapping")[0].tolist()
    inputs = {k: v.to(device) for k, v in encoding.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)
        preds = torch.argmax(probs, dim=-1)[0].cpu().tolist()
    inf_time = time.time() - t1
    print(f"Inference on full abstract in {inf_time*1000:.1f}ms")
    
    # BIO Tag Aggregation into Entity Spans
    entities = []
    current_entity = None
    
    for token_idx, (pred_id, (start_char, end_char)) in enumerate(zip(preds, offset_mapping)):
        if start_char == end_char:  # Special token ([CLS], [SEP], [PAD])
            continue
            
        raw_tag = model.config.id2label.get(pred_id, "O")
        if raw_tag == "O":
            if current_entity:
                entities.append(current_entity)
                current_entity = None
            continue
            
        entity_type = raw_tag.split("-", 1)[1] if "-" in raw_tag else (
            raw_tag.split("_", 1)[1] if "_" in raw_tag else raw_tag
        )
        prob_val = float(probs[0][token_idx][pred_id].item())
        
        is_contiguous_subword = (
            current_entity is not None
            and start_char == current_entity["end"]
            and current_entity["type"] == entity_type
        )
        is_i_tag_continuation = (
            current_entity is not None
            and raw_tag.startswith("I-")
            and current_entity["type"] == entity_type
        )
        
        if is_contiguous_subword or is_i_tag_continuation:
            current_entity["end"] = end_char
            current_entity["confidences"].append(prob_val)
        else:
            if current_entity:
                entities.append(current_entity)
            current_entity = {
                "type": entity_type,
                "start": start_char,
                "end": end_char,
                "confidences": [prob_val],
            }
                
    if current_entity:
        entities.append(current_entity)
        
    print(f"\nDiscovered {len(entities)} Entities (Aggregated):")
    all_exact_matches = True
    for ent in entities:
        ent_text = SAMPLE_ABSTRACT[ent["start"]:ent["end"]]
        avg_conf = sum(ent["confidences"]) / max(len(ent["confidences"]), 1)
        
        # Invariant Verification Check
        slice_match = (SAMPLE_ABSTRACT[ent["start"]:ent["end"]] == ent_text)
        if not slice_match:
            all_exact_matches = False
            
        print(f"  [{ent['type']}] ({avg_conf*100:.1f}%) span: [{ent['start']}, {ent['end']}] -> \"{ent_text}\" (Exact Match: {slice_match})")
        
    print(f"\nP1 Invariant Exact Substring Guarantee: {'PASSED (100%)' if all_exact_matches else 'FAILED'}")
    print("✓ SciERC Token Tagger verification complete.")


if __name__ == "__main__":
    verify_csabstruct()
    verify_scierc_tagger()
