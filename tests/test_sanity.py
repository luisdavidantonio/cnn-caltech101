import numpy as np
import torch

from src.dataset import SPLITS, load_silhouettes, make_stratified_splits
from src.models import SilhouetteCNN
from src.utils import count_params


def test_param_counts():
    assert count_params(SilhouetteCNN(1, "relu")) == 2_535_269
    assert count_params(SilhouetteCNN(3, "relu")) == 209_125
    assert SilhouetteCNN(1, "relu").flat_dim == 25088
    assert SilhouetteCNN(3, "sigmoid").flat_dim == 1152


def test_forward_shape():
    for nb in (1, 3):
        out = SilhouetteCNN(nb, "sigmoid", use_bn=True, dropout_p=0.5)(torch.zeros(4, 1, 28, 28))
        assert out.shape == (4, 101)


def test_dataset_and_splits():
    X, Y, names = load_silhouettes()
    assert X.shape == (8671, 1, 28, 28) and set(np.unique(X)) <= {0.0, 1.0}
    assert len(names) == 101
    for ratios in SPLITS.values():
        for seed in range(5):
            tr, va, te = make_stratified_splits(X, Y, *ratios, seed=seed)
            assert len(tr[1]) + len(va[1]) + len(te[1]) == len(Y)
            for _, y in (tr, va, te):
                assert len(np.unique(y)) == 101
