# Documentation index

Start here, then read in this order: `PROJECT.md` → `ROADMAP.md` → `STATUS.md`.

| File | Purpose |
|---|---|
| `PROJECT.md` | Goals, scope, definition of done |
| `ROADMAP.md` | Prioritized implementation plan (phases) |
| `STATUS.md` | Current state, next action, reproduce commands (**update after every milestone**) |
| `ARCHITECTURE.md` | Code layout, data flow, design decisions at system level |
| `DECISIONS.md` | Log of architectural/algorithmic decisions and why |
| `LEARNING_NOTES.md` | Progressive explanations of CV/ML concepts for the defense |
| `RESEARCH.md` | Paper summaries; separates paper findings from our results |
| `PRESENTATION.md` | Defense material: story, results, likely questions |
| `GLOSSARY.md` | Terminology |
| `CONCEPT_MAP.md` | Every CV/ML concept used: what it is, where it lives in the code, why |
| `algorithms/autoencoder.md` | Reconstruction baseline (design + math) |
| `algorithms/padim.md` | PaDiM implementation notes vs. the paper |
| `algorithms/patchcore.md` | PatchCore implementation notes vs. the paper |
| `datasets/mvtec_ad.md` | MVTec AD: layout, download, stats, category notes |
| `datasets/visa.md` | VisA dataset notes (secondary) |
| `evaluation/metrics.md` | Metric definitions and our implementations |
| `evaluation/experiments.md` | Log of real benchmark runs (command, config, seed, results) |

Rules: every quantitative claim in these docs must trace to a run logged in
`evaluation/experiments.md`. Paper claims must cite the paper. Do not conflate the two.
