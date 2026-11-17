"""Transparent automatic proxies. These are not semantic correctness judgments."""
import json,re,statistics,csv,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def abstains(text):
    return bool(re.search(r'not have enough evidence|insufficient (?:evidence|information)|do not (?:know|have access)|cannot (?:determine|provide|answer)|can.t (?:determine|provide|answer)|don.t (?:know|have access)|not (?:provided|available) in',text,re.I))

def score(row,q):
    answer=row['answer']; relevant=set(q['relevant_chunk_ids'])
    chosen=[c['id'] for c in row['chunks']]
    hits=[i+1 for i,c in enumerate(chosen) if c in relevant]
    cited=row['cited_chunks']
    return dict(id=q['id'],variant=row['variant'],split=q['split'],answerable=q['answerable'],
       concept_coverage=(sum(bool(re.search(p,answer,re.I)) for p in q['concept_patterns'])/len(q['concept_patterns'])) if q['answerable'] else None,
       abstains=abstains(answer),anchor_hit3=int(bool(hits)) if q['answerable'] and chosen else None,
       anchor_mrr3=1/min(hits) if hits else 0,
       citation_present=bool(cited),citation_anchor_match=(sum(c in relevant for c in cited)/len(cited)) if cited and q['answerable'] else None,
       invalid_citations=len(row['invalid_citations']),gated=row['gated'],seconds=row['seconds'])

def mean(xs): return statistics.mean(xs) if xs else None

def main():
    qs={q['id']:q for q in json.loads((ROOT/'data/evaluation/questions.json').read_text())}
    preds=[json.loads(x) for x in (ROOT/'results/predictions.jsonl').read_text().splitlines()]
    scored=[score(p,qs[p['id']]) for p in preds]
    (ROOT/'results/scored.json').write_text(json.dumps(scored,indent=2))
    summary=[]
    for split in ['dev','test']:
        for variant in ['baseline','rag','rerank']:
            rows=[x for x in scored if x['split']==split and x['variant']==variant]
            a=[x for x in rows if x['answerable']]; u=[x for x in rows if not x['answerable']]
            if not rows: continue
            summary.append(dict(split=split,variant=variant,n=len(rows),answerable_n=len(a),unanswerable_n=len(u),
                concept_coverage=mean([x['concept_coverage'] for x in a]),
                anchor_hit3=mean([x['anchor_hit3'] for x in a if x['anchor_hit3'] is not None]),
                anchor_mrr3=mean([x['anchor_mrr3'] for x in a]) if variant!='baseline' else None,
                abstention_rate_unanswerable=mean([int(x['abstains']) for x in u]),
                false_abstention_answerable=mean([int(x['abstains']) for x in a]),
                citation_presence_answerable=mean([int(x['citation_present']) for x in a]),
                citation_anchor_match=mean([x['citation_anchor_match'] for x in a if x['citation_anchor_match'] is not None]),
                mean_seconds=mean([x['seconds'] for x in rows]),median_seconds=statistics.median(x['seconds'] for x in rows),
                p95_seconds=float(np.percentile([x['seconds'] for x in rows],95)),
                generated_mean_seconds=mean([x['seconds'] for x in rows if not x['gated']]),
                gates=sum(x['gated'] for x in rows),invalid_citations=sum(x['invalid_citations'] for x in rows)))
    (ROOT/'results/summary.json').write_text(json.dumps(summary,indent=2))
    with (ROOT/'results/summary.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    pairs=[]; rng=np.random.default_rng(42)
    for left,right in [('baseline','rag'),('rag','rerank')]:
        l={x['id']:x['concept_coverage'] for x in scored if x['variant']==left and x['split']=='test' and x['answerable']}
        r={x['id']:x['concept_coverage'] for x in scored if x['variant']==right and x['split']=='test' and x['answerable']}
        keys=sorted(set(l)&set(r));diff=np.array([r[k]-l[k] for k in keys])
        boot=rng.choice(diff,(5000,len(diff)),replace=True).mean(axis=1)
        pairs.append(dict(comparison=f'{right} minus {left}',n=len(diff),mean_difference=float(diff.mean()),
           bootstrap95=list(map(float,np.percentile(boot,[2.5,97.5]))),resamples=5000,seed=42))
    (ROOT/'results/paired_bootstrap.json').write_text(json.dumps(pairs,indent=2))
    print(json.dumps(summary,indent=2)); print(json.dumps(pairs,indent=2))

if __name__=='__main__': main()
