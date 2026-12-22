Recognising silhouettes with convolutional neural networks
Soham Chakraborty and Luis David Landicho Antonio

Contents
- report.pdf             Four-page report
- code/train.py          Data loading, splitting, hyperparameter search, training, and evaluation
- code/plot.py           Summary tables and PDF figure generation
- code/requirements.txt  Python dependencies
- data/                  Caltech 101 Silhouettes dataset (28x28)

Reproducing the experiments
1. The dataset is included as data/caltech101_silhouettes_28.mat (use
   --data PATH for another location). Source:
   https://people.cs.umass.edu/~marlin/data.shtml

2. Create a virtual environment and install dependencies:

   python -m venv .venv
   source .venv/bin/activate        # On Windows: .venv\Scripts\activate
   python -m pip install -r code/requirements.txt

3. Run all training stages (hyperparameter search, core grid, and extensions):

   cd code
   python train.py --stage all

   Optional flags: --device {cpu,cuda,mps}, --seeds 0 1 2 3 4,
   --max-epochs 120, --patience 20, --out results, --data PATH.

4. Print summary tables and save PDF figures to code/figures/:

   python plot.py

Outputs
- code/results/best_hparams.json  Selected settings for each split
- code/results/runs.csv           Per-run metrics across search, core, and ext
- code/results/histories.json     Epoch-by-epoch train/val loss and accuracy
- code/figures/*.pdf              Dataset, core accuracy, learning curves, extensions

Environment and runtime
Experiments were run on an NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)
with PyTorch 2.14.1+cu126. All 175 fits took 71.7 minutes total (45 search,
60 core, and 70 extension fits).
