"""BatchNorm / Dropout ablations: 5 configs x {80/10/10, 10/10/80} x 5 seeds. Resumable."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import RESULTS

_spec = importlib.util.spec_from_file_location(
    "core_grid", Path(__file__).with_name("03_core_grid.py"))
core_grid = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(core_grid)

ABLATIONS = [
    dict(nb=3, activation="sigmoid", use_bn=True, dropout_p=0.0),
    dict(nb=3, activation="relu", use_bn=True, dropout_p=0.0),
    dict(nb=3, activation="relu", use_bn=False, dropout_p=0.5),
    dict(nb=3, activation="relu", use_bn=True, dropout_p=0.5),
    dict(nb=1, activation="relu", use_bn=False, dropout_p=0.5),
]


def main():
    configs = [cfg | {"split": split} for split in ("80/10/10", "10/10/80") for cfg in ABLATIONS]
    core_grid.run_grid(configs, RESULTS / "extension_runs.csv",
                       RESULTS / "extension_histories.json")


if __name__ == "__main__":
    main()
