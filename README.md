# Recognising silhouettes with convolutional neural networks

We compared one and three convolutional blocks with ReLU and Sigmoid on 8,671 Caltech 101 silhouettes. Five paired runs at each training fraction let us measure the effect of each change on the same test examples.

[Read the four-page report](report/main.pdf) · [Experimental decisions and limitations](EXPERIMENTS.md) · [Training code](run.py)

## Results

Mean test accuracy in percent, with sample standard deviation over five paired seeds. Each split lists training, validation and test shares in that order.

| Split | One block, ReLU | One block, Sigmoid | Three blocks, ReLU | Three blocks, Sigmoid |
|---|---:|---:|---:|---:|
| 80/10/10 | 68.8 ± 1.6 | 59.9 ± 4.6 | **72.6 ± 1.6** | 68.7 ± 1.8 |
| 40/20/40 | 65.3 ± 0.8 | 55.5 ± 2.4 | **68.6 ± 0.5** | 63.3 ± 1.5 |
| 10/10/80 | 53.7 ± 0.3 | 50.9 ± 1.2 | **56.5 ± 0.3** | 49.6 ± 1.0 |

Three-block ReLU with batch normalisation had the highest mean test accuracy on both splits where we tried extensions. It reached **76.3 ± 2.0%** on 80/10/10 and **61.0 ± 0.8%** on 10/10/80. Balanced accuracies were 70.2% and 48.2%. On 80/10/10 the mean advantage over also using dropout was one correctly classified test image per run.

## Reproduce the experiment

1. Place the [Caltech 101 Silhouettes MATLAB file](https://people.cs.umass.edu/~marlin/data.shtml) at `data/caltech101_silhouettes_28.mat`. The dataset is distributed separately.
2. Set up Python and run the tests.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

3. To verify the saved results and regenerate the figures, tables and PDF, run the commands below from the project root. The analysis verifies the data and code fingerprints, split membership, tuning paths, checkpoints, fit counts and test denominators before replacing any outputs. The LaTeX build needs pdfLaTeX with the packages listed in `report/main.tex`.

```bash
python analyze.py
(cd report && pdflatex -halt-on-error main.tex && pdflatex -halt-on-error main.tex)
```

4. To train from scratch, use a separate results directory. To resume an interrupted run, repeat the same command with the same data, device, software and path. The default device order is MPS, CUDA, CPU. Use `--device cpu` to select CPU explicitly.

```bash
python run.py --stage all --results results/reproduction
python verify_results.py --results results/reproduction
```

5. To build graphics from that repetition, run `python analyze.py --results results/reproduction`. This replaces the generated tables and figures in `report/`. Check the numerical claims in the report against the new summary before recompiling. A different device, library version or non-deterministic GPU operation can change the scores.

## Files and timing

- `run.py` accepts stages `bench`, `search`, `core`, `ext` and `all`. A full run completes tuning before testing within each partition. For separate stages run the search first. Pass `--data PATH` to the training, verification and analysis scripts to use another copy of the same MATLAB file.
- `results/grouped/` contains the published partition indices, environment, dataset summary, 15 sets of selected hyperparameters, per-run metrics and epoch histories. Run `python verify_results.py` to check them without rebuilding the report. The optional local `journals/` directory stores resumable fits.
- `test_run.py` covers the model shapes, labels, grouping, paired search, early stopping, checkpoint restoration, benchmark calculation and stale-result checks.
- The 415 fits took 32.5 minutes of recorded training and validation time on Apple MPS. Tuning took 20.0 minutes and the 130 final fits took 12.5 minutes. Allow additional time for benchmarking, test scoring and writing files.
- We used Python 3.15.3, PyTorch 2.15.0, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, pandas 3.1.1, Matplotlib 3.11.2 and pytest 9.2.0. Exact timings depend on the machine.
