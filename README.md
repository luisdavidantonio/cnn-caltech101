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
python scripts/01_eda_benchmark.py
python scripts/02_hparam_search.py
python scripts/03_core_grid.py
python scripts/04_extensions.py
python scripts/05_make_figures.py
cd report && pdflatex main.tex && pdflatex main.tex
```

The dataset is downloaded automatically into `data/` on first use.
