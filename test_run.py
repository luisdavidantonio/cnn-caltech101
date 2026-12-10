"""Unit tests for dataset splitting, model construction, batching, and step-budget training."""
import numpy as np
import pytest
import torch

from run import (SPLITS, SilhouetteCNN, count_params, evaluate, fit, iter_batches,
                 load_silhouettes, make_splits, save_json, load_json)


def test_param_counts_and_shapes():
    assert count_params(SilhouetteCNN(1, "relu")) == 2_535_269
    assert count_params(SilhouetteCNN(3, "relu")) == 209_125
    assert count_params(SilhouetteCNN(1, "relu", use_gap=True)) == 14_309
    for nb in (1, 3):
        out = SilhouetteCNN(nb, "sigmoid", use_bn=True, dropout_p=0.5)(torch.zeros(4, 1, 28, 28))
        assert out.shape == (4, 101)
    assert SilhouetteCNN(1, "relu", use_gap=True)(torch.zeros(4, 1, 28, 28)).shape == (4, 101)
    with pytest.raises(ValueError):
        SilhouetteCNN(3, "tanh")
    with pytest.raises(ValueError):
        SilhouetteCNN(2, "relu")


def test_dataset_and_splits():
    X, Y, names = load_silhouettes()
    assert X.shape == (8671, 1, 28, 28) and set(np.unique(X)) <= {0.0, 1.0}
    assert len(names) == 101
    for ratios in SPLITS.values():
        for seed in range(5):
            tr, va, te = make_splits(X, Y, ratios, seed=seed)
            assert len(tr[1]) + len(va[1]) + len(te[1]) == len(Y)
            for _, y in (tr, va, te):
                assert len(np.unique(y)) == 101


def test_iter_batches():
    x = torch.arange(10, dtype=torch.float32).reshape(10, 1)
    y = torch.arange(10, dtype=torch.int64)
    assert torch.cat([by for _, by in iter_batches(x, y, 4, shuffle=False)]).tolist() == list(range(10))
    b1 = torch.cat([by for _, by in iter_batches(x, y, 4, True, torch.Generator().manual_seed(7))]).tolist()
    b2 = torch.cat([by for _, by in iter_batches(x, y, 4, True, torch.Generator().manual_seed(7))]).tolist()
    assert b1 == b2 and sorted(b1) == list(range(10))


def test_fit_step_budget_and_checkpoint():
    torch.manual_seed(0)
    x = np.vstack([np.full((16, 1, 28, 28), -1.0, dtype=np.float32),
                   np.full((16, 1, 28, 28), 1.0, dtype=np.float32)])
    y = np.array([0] * 16 + [1] * 16, dtype=np.int64)
    model = SilhouetteCNN(3, "relu", num_classes=2)
    model, hist, info = fit(model, (x, y), (x, y), lr=1e-2, weight_decay=0.0, batch_size=8,
                            seed=0, min_steps=12, patience_steps=8, max_steps=120, augment=True)
    assert info["steps_run"] < 120
    assert info["best_val_acc"] == hist["val_acc"][info["best_epoch"] - 1]
    loss, acc, bal = evaluate(model, torch.from_numpy(x), torch.from_numpy(y), torch.nn.CrossEntropyLoss())
    assert loss >= 0.0 and 0.0 <= acc <= 1.0 and 0.0 <= bal <= 1.0


def test_save_json_atomic(tmp_path):
    p = tmp_path / "nested" / "out.json"
    save_json({"a": 1}, p)
    assert load_json(p) == {"a": 1}
    assert not p.with_suffix(".json.tmp").exists()
