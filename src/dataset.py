import urllib.request
from pathlib import Path

import numpy as np
import scipy.io
import torch
from sklearn.model_selection import train_test_split

DATA_URL = "https://people.cs.umass.edu/~marlin/data/caltech101_silhouettes_28.mat"
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "caltech101_silhouettes_28.mat"

SPLITS = {
    "80/10/10": (0.8, 0.1, 0.1),
    "40/20/40": (0.4, 0.2, 0.4),
    "10/10/80": (0.1, 0.1, 0.8),
}


def download(path=DATA_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return path
    with urllib.request.urlopen(DATA_URL) as r:
        if r.status != 200:
            raise RuntimeError(f"Download failed: HTTP {r.status}")
        path.write_bytes(r.read())
    scipy.io.loadmat(path)
    return path


def load_silhouettes(path=DATA_PATH):
    """Returns X (N,1,28,28) float32 in {0,1} (object=0, background=1), Y (N,) int64 in 0..100, classnames."""
    d = scipy.io.loadmat(download(path))
    # Rows of X are MATLAB column-major 28x28 images: reshape C-order then transpose
    # (equivalent to order='F') so silhouettes are upright. Verified in eda_samples.png.
    X = d["X"].reshape(-1, 28, 28).transpose(0, 2, 1)
    X = np.ascontiguousarray(X, dtype=np.float32)[:, None]
    Y = d["Y"].ravel().astype(np.int64) - 1
    classnames = [str(c[0]) for c in d["classnames"].ravel()]

    assert X.shape == (8671, 1, 28, 28)
    assert Y.shape == (8671,)
    assert Y.min() == 0 and Y.max() == 100 and len(np.unique(Y)) == 101
    return X, Y, classnames


def make_stratified_splits(X, Y, train_ratio, val_ratio, test_ratio, seed):
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-9
    X_tv, X_te, Y_tv, Y_te = train_test_split(
        X, Y, test_size=test_ratio, stratify=Y, random_state=seed
    )
    val_rel = val_ratio / (train_ratio + val_ratio)
    X_tr, X_va, Y_tr, Y_va = train_test_split(
        X_tv, Y_tv, test_size=val_rel, stratify=Y_tv, random_state=seed + 1000
    )
    n_classes = len(np.unique(Y))
    for name, y in (("train", Y_tr), ("val", Y_va), ("test", Y_te)):
        assert len(np.unique(y)) == n_classes, f"{name} split is missing classes"
    return (X_tr, Y_tr), (X_va, Y_va), (X_te, Y_te)


class DeviceLoader:
    """Device-resident batch iterator with the same semantics as
    DataLoader(shuffle=..., generator=g, drop_last=False): a seeded CPU randperm per epoch."""

    def __init__(self, x, y, batch_size, device, shuffle=False, generator=None):
        self.x = torch.from_numpy(x).to(device)
        self.y = torch.from_numpy(y).to(device)
        self.batch_size, self.shuffle, self.generator = batch_size, shuffle, generator

    def __len__(self):
        return (len(self.y) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.y)
        if self.shuffle:
            idx = torch.randperm(n, generator=self.generator).to(self.x.device)
            for i in range(0, n, self.batch_size):
                b = idx[i:i + self.batch_size]
                yield self.x[b], self.y[b]
        else:
            for i in range(0, n, self.batch_size):
                yield self.x[i:i + self.batch_size], self.y[i:i + self.batch_size]


def make_loaders(splits, batch_size, seed, device, eval_batch_size=1024):
    (X_tr, Y_tr), (X_va, Y_va), (X_te, Y_te) = splits
    g = torch.Generator().manual_seed(seed)
    train = DeviceLoader(X_tr, Y_tr, batch_size, device, shuffle=True, generator=g)
    val = DeviceLoader(X_va, Y_va, eval_batch_size, device)
    test = DeviceLoader(X_te, Y_te, eval_batch_size, device)
    return train, val, test
