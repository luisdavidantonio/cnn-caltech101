"""Unit tests for dataset splitting, model construction, batching, and step-budget training."""
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import run
from run import (SPLITS, SilhouetteCNN, count_params, evaluate, fit, image_groups, iter_batches,
                 load_silhouettes, save_json, load_json, split_indices, validate_partition)
from verify_results import verify_history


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


def test_embedded_dataset():
    X, Y, names = load_silhouettes()
    embedded_x, embedded_y, classes = run.decode(run.notebook_data())
    assert X.shape == (8671, 1, 28, 28) and len(names) == 101
    assert np.array_equal(X, embedded_x) and np.array_equal(Y, embedded_y) and names == classes
    assert np.array_equal(np.unique(Y), np.arange(101))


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


def test_grouped_stratification_preserves_sizes_and_prevents_leaks():
    X, Y, _ = load_silhouettes()
    groups = image_groups(X, Y)
    assert len(groups) == 8625
    assert sorted(len(g) for g in groups if len(g) > 1) == [2, 2, 2, 2, 2, 3, 16, 25]
    for ratios, sizes in zip(SPLITS.values(), [(6935, 868, 868), (3468, 1734, 3469), (867, 867, 6937)]):
        test_sets = set()
        for seed in range(5):
            indices = split_indices(X, Y, ratios, seed, groups)
            assert tuple(map(len, indices)) == sizes
            assert all(len(np.unique(Y[part])) == 101 for part in indices)
            assert np.array_equal(np.sort(np.concatenate(indices)), np.arange(len(Y)))
            # Independent check on pixel bytes, without relying on the grouping helper.
            keys = [{X[i].tobytes() for i in part} for part in indices]
            assert not (keys[0] & keys[1] or keys[1] & keys[2] or keys[0] & keys[2])
            test_sets.add(frozenset(indices[2]))
        assert len(test_sets) == 5
        repeat = split_indices(X, Y, ratios, seed, groups)
        assert all(np.array_equal(a, b) for a, b in zip(indices, repeat))


def test_bad_partition_and_conflicting_labels():
    with pytest.raises(ValueError, match="conflicting"):
        image_groups(np.ones((2, 1)), np.array([0, 1]))
    with pytest.raises(ValueError, match="Duplicate"):
        validate_partition([[0, 1], [2, 3], [4, 5]], np.array([0, 1] * 3), [[0, 2]])
    with pytest.raises(ValueError, match="Overlapping"):
        validate_partition([[0, 1], [2, 3], [2, 5]], np.array([0, 1] * 3), [])


def test_validation_ties_use_loss_and_restore_weights(monkeypatch):
    model = torch.nn.Linear(1, 2)
    sample = (np.ones((2, 1), dtype=np.float32), np.array([0, 1], dtype=np.int64))
    scores = iter([(1.2, 0.8), (1.1, 0.8), (0.9, 0.7)])

    def step(*args, **kwargs):
        with torch.no_grad():
            model.bias.add_(1)
        return 0.5, 0.8, 1

    initial = model.bias.detach().clone()
    monkeypatch.setattr(run, "train_one_epoch", step)
    monkeypatch.setattr(run, "evaluate", lambda *args: (*next(scores), 0.0))
    model, _, info = fit(model, sample, sample, lr=0.01, weight_decay=0, batch_size=2,
                         seed=0, min_steps=1, max_steps=3)
    assert info["best_epoch"] == 2
    assert torch.allclose(model.bias, initial + 2)


def test_benchmark_divides_by_observed_epoch_count(monkeypatch):
    times = iter([100.0, 112.0])
    monkeypatch.setattr(run, "time", SimpleNamespace(perf_counter=lambda: next(times)))

    def shorter_fit(*args, **kwargs):
        assert kwargs["max_steps"] == kwargs["min_steps"] == 1090
        return None, None, {"epochs_run": 6}

    monkeypatch.setattr(run, "fit", shorter_fit)
    assert run.benchmark_epoch(None, (None, range(6935)), None, torch.device("cpu")) == (2.0, 6)


def test_isolated_search_and_resume(monkeypatch, tmp_path):
    stages = ("search", "core", "ext")
    calls = Counter()
    # The first element of each subset identifies which rows reached this fit.
    X = Y = np.arange(9)
    indices = [[0, 1, 2], [3, 4, 5], [6, 7, 8]]

    def mock_fit(parts, stage, cfg, seed, hp, device):
        calls[stage] += 1
        assert [p[0].tolist() for p in parts] == (indices[:2] if stage.startswith("search") else indices)
        row = dict(stage=stage, partition=run.partition_key(cfg["split"], seed),
                   best_val_acc=0.7, best_val_loss=cfg.get("lr", 0), test_acc=None, train_time_sec=0)
        return row | cfg, {}

    monkeypatch.setattr(run, "run_experiment", mock_fit)
    for split in SPLITS:
        for seed in range(5):
            args = (X, Y, split, seed, indices, "cpu", stages, tmp_path)
            hp, records = run.run_partition(*args)
            assert hp["lr_by_act"] == {"relu": 0.0001, "sigmoid": 0.0005}
            assert run.run_partition(*args) == (hp, records)
    assert calls == {"search_A": 180, "search_B": 45, "search_C": 60, "core": 60, "ext": 70}
    monkeypatch.setitem(run.BUDGET, "min_steps", 900)
    with pytest.raises(ValueError, match="Incompatible cached"):
        run.run_partition(*args)


def test_manifest_blocks_reuse_across_protocols(tmp_path, monkeypatch):
    X, Y, _ = load_silhouettes()
    monkeypatch.setattr(run, "SEEDS", [0])
    run.prepare_partitions(X, Y, "cpu", tmp_path)
    with pytest.raises(ValueError, match="Incompatible experiment"):
        run.prepare_partitions(X, Y, "mps", tmp_path)


def test_saved_history_rejects_bad_checkpoint_and_step_count():
    row = SimpleNamespace(config_id="example", seed=1, batch_size=1, epochs_run=11,
                          steps_run=4400, best_epoch=1, best_val_loss=0.5, best_val_acc=0.8)
    hist = dict(train_acc=[0.8]*11, val_acc=[0.8]*11, train_loss=[0.4]*11, val_loss=[0.5]*11)
    verify_history(row, hist, 400)
    row.best_epoch = 2
    with pytest.raises(ValueError, match="Wrong checkpoint"):
        verify_history(row, hist, 400)
    row.best_epoch, row.steps_run = 1, 4200
    with pytest.raises(ValueError, match="Wrong stopping point"):
        verify_history(row, hist, 400)


def test_activation_and_class_scores():
    images = torch.randn(4, 1, 28, 28)
    labels = torch.tensor([0, 7, 42, 100])
    for nb in (1, 3):
        for act in ("relu", "sigmoid"):
            model = SilhouetteCNN(nb, act)
            logits = model(images)
            expected = torch.nn.NLLLoss()(torch.log_softmax(logits, dim=1), labels)
            assert torch.allclose(torch.nn.CrossEntropyLoss()(logits, labels), expected)
            assert torch.equal(logits.argmax(dim=1), torch.softmax(logits, dim=1).argmax(dim=1))


def test_near_duplicate_chains_and_exact_copies():
    samples = np.array([[0, 0, 0], [1, 1, 0], [1, 0, 0], [1, 1, 0], [0, 1, 1]])
    components = run.one_pixel_groups(samples)
    assert len(components) == 1 and set(components[0]) == {0, 1, 2, 3}
    assert not run.one_pixel_groups(samples[[0, 1, 4]])


def test_one_pixel_pair_and_every_allowed_flip(monkeypatch):
    X, Y, names = load_silhouettes()
    near = run.one_pixel_groups(X)
    assert near == ((7772, 7806),)
    a, b = near[0]
    assert names[Y[a]] == names[Y[b]] == "stop sign"
    assert np.count_nonzero(X[a] != X[b]) == 1

    # Force every eligible reflection and check it against every original image.
    monkeypatch.setattr(torch, "rand", torch.zeros)
    mirrored = run.random_flips(torch.from_numpy(X)).numpy()
    allowed = np.count_nonzero(X != X[..., ::-1], axis=(1, 2, 3)) > 8
    assert np.array_equal(mirrored[allowed], X[allowed, ..., ::-1])
    assert np.array_equal(mirrored[~allowed], X[~allowed])
    patterns = np.packbits(np.concatenate((X, mirrored[allowed])).astype(np.uint8).reshape(-1, 784), axis=1)
    codes = [int.from_bytes(p, "big") for p in patterns]
    originals = set(codes[:len(X)])
    assert not originals.intersection(codes[len(X):])
    assert not any((k ^ (1 << i)) in originals for k in codes[len(X):] for i in range(784))
    for parts in run.partitions(X, Y, image_groups(X, Y)).values():
        assert all((a in part) == (b in part) for part in parts)
