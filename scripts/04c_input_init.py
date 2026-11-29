"""Input/init ablation, NB=3, 2 splits x 5 seeds: [-1,1] inputs and Glorot init (lab/MATLAB defaults),
plus the course-provided z-scored inputs and a train-only z-score (leakage control)."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.train import ABLATION_FIELDS
from src.utils import RESULTS

_spec = importlib.util.spec_from_file_location(
    "core_grid", Path(__file__).with_name("03_core_grid.py"))
core_grid = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(core_grid)

VARIANTS = [
    dict(input_scale="m1", init="default"),
    dict(input_scale="01", init="glorot"),
    dict(input_scale="m1", init="glorot"),
    dict(input_scale="zprov", init="default"),
    dict(input_scale="ztrain", init="default"),
]


def main():
    configs = [dict(nb=3, activation=act, split=split) | v
               for split in ("80/10/10", "10/10/80") for act in ("relu", "sigmoid")
               for v in VARIANTS]
    core_grid.run_grid(configs, RESULTS / "input_init_runs.csv",
                       RESULTS / "input_init_histories.json", fields=ABLATION_FIELDS)


if __name__ == "__main__":
    main()
