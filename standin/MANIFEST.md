# Stand-in papers

Two public arXiv papers used as test input until the real corpus arrives.
They exercise PDF parsing, extraction and graph building end to end. The
PDFs are not committed.

Downloaded 2026-12-24 from `https://arxiv.org/pdf/<id>`.

| File | arXiv id | Title | Authors | Category | Pages | Why this one |
|---|---|---|---|---|---|---|
| `2312.00964v3.pdf` | 2312.00964v3 | Permutation Entropy for Signal Analysis | Bill Kay, Audun Myers, Thad Boydston, Emily Ellwein, Cameron Mackenzie, Iliana Alvarez, Erik Lentz | cs.IT | 15 | A methods paper: parameters, variants of the measure, example signals. Rich in concept and parameter relations |
| `2612.14744v1.pdf` | 2612.14744v1 | Structure-Preserving Prediction of Plasma Turbulence via Permutation Entropy-Guided Learning | Jiahong Chen, Wenhao Huang, Zhibin Wang, Jian Chen | physics.plasm-ph | 19 | An application paper: a PE-guided autoencoder-Transformer for reconstruction and prediction. Datasets, baselines and error metrics |

Versions: 2312.00964v3 submitted 2023-12-01, updated 2024-07-18.
2612.14744v1 submitted 2026-12-09.

Source of the metadata: the arXiv API (`export.arxiv.org/api/query`), read
2026-12-24. It returned no licence field for either record. Both files are
used here as local test input only.
