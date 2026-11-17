# Dataset card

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
The development set is available for inspection. No tuning is performed in the
initial benchmark, and no claim of independent human testing is made.

Some source-anchored questions were adapted from an earlier broad prototype. The test split is a fixed reporting subset, not an independently unseen or blind benchmark.
