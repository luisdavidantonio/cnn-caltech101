# Caltech 101 Silhouettes

[Open the self-contained notebook](cnn_caltech101.ipynb) · [Read the four-page report](report/main.pdf) · [Experimental decisions](EXPERIMENTS.md)

The [submission ZIP](submission/CNN_Caltech101_Chakraborty_Antonio.zip) contains just the notebook and four-page PDF. The scripts below are optional.

In Colab, choose **Runtime → Run all**. The preview trains one model for eight epochs, then checks and displays the recorded results. Set `STAGE = "all"` to repeat the experiment on a GPU. The notebook includes all 8,671 images, labels, 415 fit records and epoch histories.

## Mean test accuracy

Percent correct ± sample standard deviation over five paired seeds. Each split gives the training, validation and test shares.

| Split | 1 ReLU | 1 Sigmoid | 3 ReLU | 3 Sigmoid |
|---|---:|---:|---:|---:|
| 80/10/10 | 68.8 ± 1.6 | 59.9 ± 4.6 | **72.6 ± 1.6** | 68.7 ± 1.8 |
| 40/20/40 | 65.0 ± 1.0 | 54.6 ± 3.8 | **68.6 ± 0.6** | 63.7 ± 1.8 |
| 10/10/80 | 53.6 ± 0.3 | 49.9 ± 2.1 | **56.4 ± 0.4** | 50.2 ± 0.7 |

Identical images and the one-pixel stop-sign pair stay together. Training flips skip near-symmetric silhouettes. Each split and seed has its own validation search. Three-block ReLU with batch normalisation reached 76.3% on 80/10/10 and 60.8% on 10/10/80.

## Python scripts

The scripts read the embedded images if the original MATLAB file is absent. Use `--data PATH` to supply a copy. Run the following from the project root in a Python environment.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python verify_results.py
python analyze.py
```

The last two commands check `results/grouped/` and regenerate the four PDF figures and four LaTeX tables in `report/`. To rebuild the PDF, run `pdflatex -halt-on-error main.tex` twice inside `report/`.

## Repeat the experiment

```bash
python run.py --stage all --results results/reproduction
python verify_results.py --results results/reproduction
python analyze.py --results results/reproduction
```

Repeat the training command to resume completed fits with matching code, data, device and PyTorch version. Other stages are `bench`, `search`, `core` and `ext`. The last two complete missing searches automatically. The 285 tuning fits, 60 baselines and 70 extensions totalled 36.1 minutes of training and validation on Apple MPS. Hardware can affect scores and timings.
