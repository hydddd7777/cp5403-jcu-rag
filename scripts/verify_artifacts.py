"""Verify corpus, run inputs and prediction completeness without loading models."""
from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parents[1]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
sources=json.loads((ROOT/'data/sources.json').read_text())
for s in sources:
    assert sha(ROOT/'data/raw'/f'{s["id"]}.html')==s['sha256'],s['id']
    assert sha(ROOT/'data/processed'/f'{s["id"]}.txt')==s['text_sha256'],s['id']
run=json.loads((ROOT/'results/run.json').read_text())
for relative,digest in run['input_hashes'].items():assert sha(ROOT/relative)==digest,relative
questions=json.loads((ROOT/'data/evaluation/questions.json').read_text())
rows=[json.loads(s) for s in (ROOT/'results/predictions.jsonl').read_text().splitlines()]
expected={(q['id'],v) for q in questions for v in ['baseline','rag','rerank']}
actual={(r['id'],r['variant']) for r in rows}
assert actual==expected and len(rows)==len(expected)
assert all(r['seconds']>=0 and r['answer'].strip() for r in rows)
print(f'PASS: {len(sources)} source hashes, run inputs and {len(rows)} unique predictions')

