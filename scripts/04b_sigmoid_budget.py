"""Robustness check: NB=3 Sigmoid with a longer budget (max 150, min 100 epochs), all splits x 5 seeds.

Motivated by core-grid diagnostics: one 10/10/80 seed stopped on the initial plateau and
several 40/20/40 runs peaked at the 100-epoch cap. The main grid keeps the locked protocol.
"""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import SPLITS
from src.utils import RESULTS

_spec = importlib.util.spec_from_file_location(
    "core_grid", Path(__file__).with_name("03_core_grid.py"))
core_grid = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(core_grid)

BUDGET = {"max_epochs": 150, "min_epochs": 100}


def main():
    configs = [dict(nb=3, activation="sigmoid", split=s) for s in SPLITS]
    core_grid.run_grid(configs, RESULTS / "sigmoid_budget_runs.csv",
                       RESULTS / "sigmoid_budget_histories.json", hp_override=BUDGET)


if __name__ == "__main__":
    main()
