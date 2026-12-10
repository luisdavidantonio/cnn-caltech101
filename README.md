# CNNs on CalTech 101 Silhouettes

Controlled CNN study on `caltech101_silhouettes_28.mat` (8,671 binary 28×28 silhouettes, 101 classes) in PyTorch.

Core grid: depth (`NB=1` vs `NB=3`) × activation (ReLU vs Sigmoid) × split (80/10/10, 40/20/40, 10/10/80), 5 paired seeds each, plus BatchNorm, Dropout, Horizontal-Flip, and Global Average Pooling extensions.

## Structure

- `run.py` — dataset loader, `SilhouetteCNN`, step-budget Adam training, and CLI stages (`bench`, `search`, `core`, `ext`, `all`)
- `analyze.py` — generates PDF figures, LaTeX tables in `report/`, and summary metrics from `results/runs.csv`
- `test_run.py` — unit tests for shapes, param counts, splits, batching, step-budget early stopping, and atomic JSON writes
- `report/main.tex` — 4-page summary report (`report/main.pdf`)

## Setup & Reproduce

`caltech101_silhouettes_28.mat` is not bundled; copy it into `data/caltech101_silhouettes_28.mat` before running `pytest -q`, `python run.py --stage all` (also accepts `--data PATH`), or `python analyze.py`.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q
python run.py --stage all
python analyze.py
cd report && pdflatex main.tex && pdflatex main.tex
```

## Headline results (test accuracy %, mean ± std over 5 paired seeds)

| Split | NB=1 ReLU | NB=1 Sigmoid | NB=3 ReLU | NB=3 Sigmoid |
|---|---|---|---|---|
| 80/10/10 | 69.5 ± 1.4 | 59.0 ± 0.9 | **73.2 ± 1.4** | 70.8 ± 1.8 |
| 40/20/40 | 64.2 ± 0.6 | 56.3 ± 0.8 | **68.3 ± 0.8** | 64.2 ± 0.9 |
| 10/10/80 | 53.5 ± 0.3 | 51.1 ± 0.8 | **55.7 ± 0.8** | 50.5 ± 0.8 |

Best extension: `NB=3 ReLU + BN + Dropout(0.5)` reaches **77.4 ± 0.5%** overall (71.6% balanced accuracy) on 80/10/10, and **61.5 ± 0.4%** (49.6% balanced) on 10/10/80. See `report/main.pdf` for full analysis.
