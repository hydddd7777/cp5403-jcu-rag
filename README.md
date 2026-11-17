# JCU Assignment Extension and Submission Assistant

CP5403 Assessment 2 individual project. A working local comparison of
direct Qwen generation, dense RAG and dense RAG with a cross encoder reranker.
Codex assisted with the implementation, synthetic benchmark and written materials.
The included report and AI declaration describe that assistance explicitly.

Repository: https://github.com/hydddd7777/cp5403-jcu-rag

This repository is private. The assessor needs access to view or clone it.

## What is included

- Selected assignment-related excerpts from four official JCU HTML snapshots, collected 17 November 2026.
- 26 source-linked chunks and cached MiniLM embeddings.
- 40 AI-authored questions with reference answers, evidence anchors and fixed splits.
- 120 actual local model responses, scores, citation traces and timings.
- Source code, unit tests, package lockfile and pinned model revisions.
- English report source and qualitative audit. Office deliverables are provided separately through LearnJCU.

## Requirements

The tested generation backend requires **macOS on Apple Silicon**. The experiment
ran on an Apple M5 with 16 GB unified memory, Python 3.12.14 and MLX.
This version does not implement a Windows/Linux generation backend.
First setup needs Internet access and approximately 1–2 GB for model downloads,
plus Python packages. No paid generation API key is required.

## Run on this computer

If needed, run `chmod +x "Run Demo.command"` once, then double-click `Run Demo.command`. It uses the already installed task environment
and downloaded model cache when they are present. Open http://localhost:8501.
If the server is already running, use the existing page rather than launching twice.
Closing the terminal stops that server. This local shortcut is not a portable environment.

## Fresh setup on another Apple Silicon Mac

Use Python 3.12. In Terminal, change to this project folder and run:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
export HF_HOME="$PWD/.cache/huggingface"
python scripts/download_models.py
python -m streamlit run app.py --server.headless true --server.address 127.0.0.1 --browser.gatherUsageStats false
```

The original pretrained model weights are not duplicated in the compact submission
archive. `src/rag.py`, `models_manifest.json` and `results/run.json` identify the exact
repositories and revisions. The download script fetches them from their original
hosts. No additional model was trained or fine-tuned for this RAG-only project.
After the first download, the cached models can run locally without a generation service.

## Demonstration

1. Select Basic RAG and ask `How long is a JCU short term extension?`.
2. Open an evidence panel and follow the official source link.
3. Ask `What is my current grade in CP5403?` to demonstrate insufficient evidence.
4. Compare a direct answer to `What evidence is required for a short term extension?`.
5. Do not use this prototype to make decisions about real applications; inspect the current official rules.

## Verify and reproduce

From the project folder in the activated environment:

```bash
python -m pytest -q
python scripts/verify_artifacts.py
python scripts/summarize.py
```

The summarizer recomputes summaries from existing raw predictions. To rerun
inference with separate results while retaining the supplied benchmark:

```bash
mv results results_supplied
mkdir results
python scripts/evaluate.py
python scripts/summarize.py
```

Use the supplied fixed corpus for a comparable run. `scripts/collect.py` downloads
new snapshots and changes provenance hashes; it is **not** part of exact reproduction.
If intentionally refreshing data, regenerate questions/anchors, rebuild embeddings
and run a new benchmark. Never combine old predictions with changed inputs.
The evaluator rejects mismatching run fingerprints and resumes matching runs.

## Evaluation interpretation

There are 8 development and 32 test items (26 answerable and 6 unavailable).
The corpus contains 1,951 words across 26 chunks. Some questions were adapted
from the earlier broad prototype: the test subset is a fixed reporting subset,
not an independently unseen benchmark. No new parameter tuning was conducted.
Concept coverage is 51.9%, 92.3% and 84.6% for direct, basic and reranked variants.
**This is regex concept coverage, not answer accuracy.** Reranking improves
anchor ranking but lowers concept coverage in this run. Its paired interval
includes both negative and positive changes, so no reliable benefit is claimed.
Basic RAG is the default learning application; reranking is an optional comparison.
See `results/qualitative_audit.md` for actual mistakes, including q09 confused
conditions, q21 misleading qualifications and q38/q39 invented subject-specific
rules. Each RAG version abstains on only 4 of 6 unavailable test questions.
No independent human validation is claimed. Citation measures are proxies,
not entailment ratings. Timing excludes loading and includes gated responses.
The indexed submission advice contains guide links, not the full linked guides.
The system must not confirm personal approvals, course-specific AI permissions
or individual subject exemptions from these general sources.

## Submission status

The local report, presentation and AI declaration contain the identity verified
from LearnJCU. Personal identity fields are omitted from the report source in
this repository. The actual repository URL is included in the local report.
The repository remains private; the student asked not to send the assessor
invitation at this stage. Assessor access has therefore not been granted.

Peer presentation feedback has not been received. The slides state this and
separately discuss a technical reflection supported by benchmark evidence.
That technical reflection does not fulfil the requirement to respond to real
peer feedback. Independent student review and the oral presentation remain
necessary. No materials have been submitted to LearnJCU.

## Ownership

JCU source documents remain subject to JCU's terms. Model weights remain subject
to their original model licences. This educational prototype is not an official
JCU service. Raw source snapshots retain provenance for assessment and audit.

