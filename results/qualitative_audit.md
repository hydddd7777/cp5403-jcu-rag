# Qualitative audit of the narrowed project

Codex inspected eight held-out cases after inference. These observations are not independent human ratings and do not estimate accuracy.

| Item | Observation |
|---|---|
| q01 | Direct generation is vague about duration; both RAG variants supply the source-supported duration. |
| q07 | Direct generation abstains; both RAG variants find the rule about medical consultations. |
| q09 | Both RAG variants find relevant conditions but add unsupported restrictions or confuse evidence and application deadlines. |
| q21 | The direct model invents a different penalty. Both RAG answers include the expected number but also misleading qualifications. |
| q29 | Dense RAG supplies the normal processing timeframe; reranking produces a worse explanation and confuses duration with processing time. |
| q31 | Both RAG versions identify the linked submission guide but invent or conflate other guide titles and reach the output limit. The full help guide is not indexed. |
| q38 | Both RAG versions invent CP5403-specific AI rules from unrelated general procedures. The baseline abstains. |
| q39 | Both RAG versions infer a specific subject exemption from the existence of possible exemptions. The baseline abstains. |

These examples show that retrieval ranking, keyword coverage and valid citation numbers do not establish complete factual correctness. Actual subject outlines and personal records are outside the selected corpus.
