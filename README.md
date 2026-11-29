# Lab 2 — CNNs on CalTech 101 Silhouettes

Controlled CNN study on `caltech101_silhouettes_28.mat` (8,671 binary 28×28 silhouettes, 101 classes) in PyTorch.

Core grid: depth (`NB=1` vs `NB=3`) × activation (ReLU vs Sigmoid) × split (80/10/10, 40/20/40, 10/10/80), 5 paired seeds each, plus BatchNorm/Dropout ablations.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce

```bash
pytest -q tests
python scripts/01_eda_benchmark.py
python scripts/02_hparam_search.py
python scripts/03_core_grid.py
python scripts/04_extensions.py
python scripts/04b_sigmoid_budget.py
python scripts/05_make_figures.py
cd report && pdflatex main.tex && pdflatex main.tex
```

Copy the course-provided `caltech101_silhouettes_28.mat`, `caltech101_silhouettes_28_X.txt.gz` and `caltech101_silhouettes_28_Y.txt.gz` into `data/`. The `.mat` is checksum-verified; if it is missing, the identical public copy is downloaded. The `.txt.gz` files are only needed for `scripts/04c_input_init.py`.

## Headline results (test accuracy, mean ± std over 5 paired seeds)

| Split | NB=1 ReLU | NB=1 Sigmoid | NB=3 ReLU | NB=3 Sigmoid |
|---|---|---|---|---|
| 80/10/10 | 69.5 ± 1.4 | 56.1 ± 1.3 | **73.2 ± 1.4** | 69.6 ± 1.9 |
| 40/20/40 | 64.2 ± 0.6 | 52.3 ± 0.9 | **68.0 ± 1.1** | 63.3 ± 1.1 |
| 10/10/80 | 53.6 ± 0.3 | 49.8 ± 0.8 | **55.6 ± 0.7** | 38.9 ± 16.6 |

The best extension is NB=3 ReLU + BatchNorm + Dropout(0.5) at 77.3 ± 0.2 on 80/10/10. The full analysis is in `report/main.pdf`.
