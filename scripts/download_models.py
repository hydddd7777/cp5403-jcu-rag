"""Download only the three pinned model snapshots to HF_HOME."""
import sys,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('HF_HOME',str(ROOT/'.cache/huggingface'))
sys.path.insert(0,str(ROOT))
from src.rag import REVISIONS
from huggingface_hub import snapshot_download
manifest=[]
for repo,revision in REVISIONS.items():
    local=snapshot_download(repo,revision=revision,ignore_patterns=['onnx/*','openvino/*','*.bin','*.h5','*.msgpack','*.ot','rust_model.ot'])
    manifest.append(dict(repository=repo,revision=revision,local_cache_path=local))
    print(repo,revision,flush=True)
(ROOT/'models_manifest.json').write_text(json.dumps(manifest,indent=2))

