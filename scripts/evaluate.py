"""Run genuine local inference and retain raw predictions. Resume only matching runs."""
from pathlib import Path
import argparse,datetime,hashlib,json,platform,sys,time,importlib.metadata,subprocess
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.rag import Application,CONFIG,MODEL,EMBEDDER,RERANKER,REVISIONS

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    questions=json.loads((ROOT/'data/evaluation/questions.json').read_text())
    if args.limit: questions=questions[:args.limit]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [ROOT/'src/rag.py',ROOT/'data/evaluation/questions.json',ROOT/'data/sources.json']}
    fingerprint=hashlib.sha256(json.dumps([CONFIG,hashes],sort_keys=True).encode()).hexdigest()
    out=ROOT/'results/predictions.jsonl'; meta=ROOT/'results/run.json'
    if out.exists() and meta.exists() and json.loads(meta.read_text())['fingerprint']!=fingerprint:
        raise RuntimeError('Run inputs changed. Archive existing results before rerunning.')
    metadata=dict(fingerprint=fingerprint,input_hashes=hashes,config=CONFIG,model=MODEL,
       embedder=EMBEDDER,reranker=RERANKER,revisions=REVISIONS,started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
       platform=platform.platform(),python=sys.version,machine=platform.machine(),
       packages={p:importlib.metadata.version(p) for p in ['mlx-lm','mlx','sentence-transformers','torch','transformers','numpy']},
       timing='Warm model, sequential single-process wall time; includes retrieval and generation, excludes initialization',
       dataset='AI-authored source-linked synthetic questions; no independent human validation')
    if not meta.exists(): meta.write_text(json.dumps(metadata,indent=2))
    print('Loading all models',flush=True)
    app=Application(); app.retriever.load_reranker()
    print('Warming up',flush=True)
    for variant in ['baseline','rag','rerank']: app.ask('What is special consideration?',variant)
    existing=[json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    done={(x['id'],x['variant']) for x in existing}
    with out.open('a') as f:
        for j,q in enumerate(questions):
            variants=['baseline','rag','rerank']; shift=j%3
            variants=variants[shift:]+variants[:shift]
            for variant in variants:
                if (q['id'],variant) in done: continue
                result=app.ask(q['question'],variant)
                result.update(id=q['id'],split=q['split'],answerable=q['answerable'])
                f.write(json.dumps(result)+'\n'); f.flush()
                print(q['id'],variant,round(result['seconds'],2),result['answer'][:85].replace('\n',' '),flush=True)
    metadata=json.loads(meta.read_text())
    metadata['completed_at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    metadata['prediction_count']=sum(1 for _ in out.open())
    meta.write_text(json.dumps(metadata,indent=2))

if __name__=='__main__': main()
