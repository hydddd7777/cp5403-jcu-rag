"""AI-authored, source-checked benchmark. Not an independently validated human test set."""
import json,re,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.rag import make_chunks
specifications=json.loads((ROOT/'data/evaluation/specifications.json').read_text())
ROWS=[(q['question'],q['source_id'],q['evidence_anchor'],q['concept_patterns'],q['reference_answer']) for q in specifications if q['answerable']]
UNKNOWN=[q['question'] for q in specifications if not q['answerable']]

def main():
    chunks=make_chunks(); data=[]
    for i,(q,sid,anchor,concepts,reference) in enumerate(ROWS,1):
        text=(ROOT/'data/processed'/f'{sid}.txt').read_text()
        normalized=' '.join(text.split()); needle=' '.join(anchor.split())
        if needle not in normalized: raise ValueError((i,needle))
        start=len(normalized[:normalized.index(needle)].split()); end=start+len(needle.split())
        relevant=[c['id'] for c in chunks if c['source_id']==sid and c['word_start']<=start and c['word_end']>=end]
        if not relevant:
            relevant=[c['id'] for c in chunks if c['source_id']==sid and min(end,c['word_end'])-max(start,c['word_start'])>=0.7*(end-start)]
        assert relevant,(i,start,end)
        data.append(dict(id=f'q{i:02}',question=q,answerable=True,source_id=sid,
          evidence_anchor=needle,relevant_chunk_ids=relevant,concept_patterns=concepts,
          reference_answer=reference,split='dev' if i%5==0 else 'test'))
    for q in UNKNOWN:
        i=len(data)+1
        data.append(dict(id=f'q{i:02}',question=q,answerable=False,source_id=None,
          evidence_anchor=None,relevant_chunk_ids=[],concept_patterns=[],
          reference_answer='I do not have enough evidence to answer this question.',split='dev' if i%5==0 else 'test'))
    path=ROOT/'data/evaluation/questions.json'
    path.write_text(json.dumps(data,indent=2))
    (ROOT/'data/evaluation/dataset_card.md').write_text('''# Dataset card

40 English questions, 32 answerable and 8 deliberately unavailable questions.
The split rule is fixed before inference: every fifth item is development data
(8 items); the remaining 32 are held out (26 answerable, 6 unavailable).
Questions and reference answers were authored with Codex assistance and checked
against explicit source anchors by code. They are not human-validated labels.
Only one listed evidence anchor is annotated per question. Other chunks can also
be relevant, so retrieval metrics are conservative anchor-hit measurements.
Unanswerable means absent from this fixed four-source excerpt corpus, not unknowable
in principle. No student records or private account information are included.
This is a narrow, synthetic benchmark, not a representative user study.
Some source-anchored questions were adapted from an earlier broad prototype;
the test split is a fixed reporting subset, not an independently blind benchmark.
The development set is available for inspection. No tuning is performed in the
initial benchmark, and no claim of independent human testing is made.
''')
    print(len(data),'questions',hashlib.sha256(path.read_bytes()).hexdigest())

if __name__=='__main__': main()
