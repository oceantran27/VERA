import json

with open('backend/app/evaluation/data/concept_alignment_all_labeled_pairs.json', 'r', encoding='utf-8') as f:
    pairs = json.load(f)

clean_pairs = 0
dirty_pairs = 0
reasons = {'mention_a_not_in_context': 0, 'mention_b_not_in_context': 0}
dirty_examples = []

for p in pairs:
    m_a = p.get('mention_a', {})
    m_b = p.get('mention_b', {})
    text_a = m_a.get('text', '').strip().lower()
    text_b = m_b.get('text', '').strip().lower()
    ctx_a = m_a.get('context_claim', '').strip().lower()
    ctx_b = m_b.get('context_claim', '').strip().lower()
    
    a_ok = text_a in ctx_a if ctx_a else False
    b_ok = text_b in ctx_b if ctx_b else False
    
    if not a_ok:
        reasons['mention_a_not_in_context'] += 1
    if not b_ok:
        reasons['mention_b_not_in_context'] += 1
        
    if a_ok and b_ok:
        clean_pairs += 1
    else:
        dirty_pairs += 1
        if len(dirty_examples) < 5:
            dirty_examples.append({
                'pair_id': p.get('pair_id'),
                'text_a': text_a, 'ctx_a': ctx_a, 'a_ok': a_ok,
                'text_b': text_b, 'ctx_b': ctx_b, 'b_ok': b_ok,
            })

print(f"Total labeled pairs: {len(pairs)}")
print(f"Clean pairs (both mentions in context): {clean_pairs} ({clean_pairs/len(pairs)*100:.2f}%)")
print(f"Dirty pairs: {dirty_pairs} ({dirty_pairs/len(pairs)*100:.2f}%)")
print(f"Breakdown: {reasons}")

print("\nExamples of dirty pairs in gold set:")
for ex in dirty_examples:
    print(f"Pair {ex['pair_id']}:")
    if not ex['a_ok']:
        print(f"  [!] Mention A '{ex['text_a']}' NOT in Context A:\n      '{ex['ctx_a']}'")
    if not ex['b_ok']:
        print(f"  [!] Mention B '{ex['text_b']}' NOT in Context B:\n      '{ex['ctx_b']}'")
