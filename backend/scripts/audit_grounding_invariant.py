import glob
import re
import json

logs = sorted(glob.glob('backend/logs/pipeline_runs/run_20260914_*.md'))
print(f"Total log files found: {len(logs)}")

total_claims = 0
claims_in_abstract = 0
claims_not_in_abstract = 0

total_entities = 0
span_exact_matches = 0
span_mismatches = 0

entity_in_claim_count = 0
entity_not_in_claim_count = 0

sample_span_mismatches = []
sample_claim_mismatches = []
sample_entity_not_in_claim = []

for log_path in logs:
    with open(log_path, 'r', encoding='utf-8') as f:
        text = f.read().replace('\r\n', '\n')
    
    # Split by paper header
    paper_blocks = re.split(r'#### Paper \[\d+/\d+\]:', text)
    for block in paper_blocks[1:]:
        # Find abstract
        abs_pos = block.find('**Abstract**:')
        claims_pos = block.find('- **Extracted Claims')
        if abs_pos == -1 or claims_pos == -1:
            continue
            
        abs_text = block[abs_pos + len('**Abstract**:'):claims_pos].strip()
        lines = [line.lstrip('>').strip() for line in abs_text.splitlines() if line.strip()]
        abstract = ' '.join(lines)
        
        # Find json block after claims_pos
        json_start = block.find('```json', claims_pos)
        if json_start == -1:
            continue
        json_start += len('```json')
        json_end = block.find('```', json_start)
        if json_end == -1:
            continue
            
        json_str = block[json_start:json_end].strip()
        try:
            claims_data = json.loads(json_str)
        except Exception as e:
            continue
            
        for c in claims_data:
            c_text = c.get('text', '')
            total_claims += 1
            if c_text in abstract:
                claims_in_abstract += 1
            else:
                claims_not_in_abstract += 1
                if len(sample_claim_mismatches) < 3:
                    sample_claim_mismatches.append({
                        "claim": c_text,
                        "abstract_snippet": abstract[:150] + "..."
                    })
                
            entities = c.get('entities', [])
            for e in entities:
                total_entities += 1
                e_text = e.get('text', '')
                span = e.get('span', [0, 0])
                start, end = span[0], span[1]
                
                # Check 1: Does abstract[start:end] == e_text?
                if 0 <= start < len(abstract) and 0 < end <= len(abstract) and abstract[start:end] == e_text:
                    span_exact_matches += 1
                else:
                    span_mismatches += 1
                    if len(sample_span_mismatches) < 3:
                        actual = abstract[start:end] if 0 <= start < len(abstract) and start < end <= len(abstract) else "OUT_OF_BOUNDS"
                        sample_span_mismatches.append({
                            "entity_text": e_text,
                            "reported_span": [start, end],
                            "abstract_slice": actual
                        })
                    
                # Check 2: Does entity.text exist in claim.text?
                if e_text in c_text:
                    entity_in_claim_count += 1
                else:
                    entity_not_in_claim_count += 1
                    if len(sample_entity_not_in_claim) < 3:
                        sample_entity_not_in_claim.append({
                            "entity_text": e_text,
                            "claim_text": c_text
                        })

print("=" * 60)
print("AUDIT RESULTS ACROSS 24 PIPELINE RUNS:")
print("=" * 60)
print(f"Total Papers / Claims Audited: {total_claims} claims")
print(f"  - Claim is exact substring of abstract: {claims_in_abstract} ({claims_in_abstract/total_claims*100:.2f}%)")
print(f"  - Claim is NOT substring of abstract:  {claims_not_in_abstract} ({claims_not_in_abstract/total_claims*100:.2f}%)")
print("-" * 60)
print(f"Total Entities Audited: {total_entities} entities")
print(f"  - Span abstract[start:end] == entity.text: {span_exact_matches} ({span_exact_matches/total_entities*100:.2f}%)")
print(f"  - Span mismatch / hallucinated:          {span_mismatches} ({span_mismatches/total_entities*100:.2f}%)")
print("-" * 60)
print(f"Entity-Claim Attachment:")
print(f"  - Entity text in Claim text:             {entity_in_claim_count} ({entity_in_claim_count/total_entities*100:.2f}%)")
print(f"  - Entity text NOT in Claim text:         {entity_not_in_claim_count} ({entity_not_in_claim_count/total_entities*100:.2f}%)")
print("=" * 60)

print("\n--- SAMPLE 1: Claim rewritten / not substring ---")
for s in sample_claim_mismatches:
    print(f"CLAIM: {s['claim']}")
    print(f"ABSTRACT SNIPPET: {s['abstract_snippet']}\n")

print("\n--- SAMPLE 2: Span hallucination (abstract[start:end] != entity.text) ---")
for s in sample_span_mismatches:
    print(f"ENTITY TEXT: {s['entity_text']}")
    print(f"REPORTED SPAN: {s['reported_span']}")
    print(f"ACTUAL ABSTRACT SLICE: {repr(s['abstract_slice'])}\n")

print("\n--- SAMPLE 3: Entity attached to claim that doesn't contain it ---")
for s in sample_entity_not_in_claim:
    print(f"ENTITY TEXT: {s['entity_text']}")
    print(f"CLAIM TEXT: {s['claim_text']}\n")
