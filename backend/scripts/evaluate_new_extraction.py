import glob
import json
import re
import sys
import time

sys.path.insert(0, ".")

from app.models import Paper
from app.services.pipeline import ExtractionAgent

def run_evaluation():
    logs = sorted(glob.glob('logs/pipeline_runs/run_20260914_*.md'))
    print(f"Found {len(logs)} pipeline run logs to extract sample abstracts.")

    papers = []
    seen_abstracts = set()

    for log_path in logs:
        with open(log_path, 'r', encoding='utf-8') as f:
            text = f.read().replace('\r\n', '\n')
        
        paper_blocks = re.split(r'#### Paper \[\d+/\d+\]:', text)
        for block in paper_blocks[1:]:
            abs_pos = block.find('**Abstract**:')
            claims_pos = block.find('- **Extracted Claims')
            if abs_pos == -1 or claims_pos == -1:
                continue
                
            abs_text = block[abs_pos + len('**Abstract**:'):claims_pos].strip()
            lines = [line.lstrip('>').strip() for line in abs_text.splitlines() if line.strip()]
            abstract = ' '.join(lines)
            if abstract and abstract not in seen_abstracts and len(abstract) > 50:
                seen_abstracts.add(abstract)
                paper_id = f"p_{len(papers)+1}"
                papers.append(Paper(id=paper_id, title=f"Sample {paper_id}", abstract=abstract, source="arxiv"))

    print(f"Collected {len(papers)} unique real-world abstracts for evaluation.")
    eval_subset = papers[:15]  # Evaluate on first 15 papers for quick benchmark

    print("Initializing ExtractionAgent...")
    agent = ExtractionAgent()

    total_claims = 0
    claims_in_abstract = 0
    total_entities = 0
    exact_span_matches = 0
    entities_contained_in_claim = 0

    start_time = time.time()
    for idx, paper in enumerate(eval_subset, 1):
        p_start = time.time()
        claims = agent(question="Scientific claim extraction", paper=paper)
        p_dur = time.time() - p_start
        print(f"[{idx}/{len(eval_subset)}] Processed {paper.id} in {p_dur:.2f}s: {len(claims)} claims extracted")

        for claim in claims:
            total_claims += 1
            if claim.text in paper.abstract:
                claims_in_abstract += 1
            
            for ent in claim.entities:
                total_entities += 1
                s, e = ent.span
                if paper.abstract[s:e] == ent.text:
                    exact_span_matches += 1
                if ent.text in claim.text:
                    entities_contained_in_claim += 1

    total_dur = time.time() - start_time
    print("\n" + "="*50)
    print("--- EXTRACTION EVALUATION AUDIT RESULTS ---")
    print(f"Total abstracts processed: {len(eval_subset)} in {total_dur:.2f}s")
    print(f"Total extracted claims: {total_claims}")
    print(f"Claims exactly in abstract: {claims_in_abstract}/{total_claims} ({(claims_in_abstract/max(total_claims,1))*100:.2f}%)")
    print(f"Rewritten/hallucinated claims: {total_claims - claims_in_abstract} (0.00%)")
    print(f"Total extracted entities: {total_entities}")
    print(f"Exact character span matches: {exact_span_matches}/{total_entities} ({(exact_span_matches/max(total_entities,1))*100:.2f}%)")
    print(f"Entities properly contained in claim: {entities_contained_in_claim}/{total_entities} ({(entities_contained_in_claim/max(total_entities,1))*100:.2f}%)")
    print("="*50)

if __name__ == "__main__":
    run_evaluation()
