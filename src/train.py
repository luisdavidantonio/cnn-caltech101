import copy
import time

import torch
import torch.nn as nn

from .dataset import (SPLITS, load_provided_zscore, make_loaders, make_stratified_splits,
                      zscore_from_train)
from .models import SilhouetteCNN
from .utils import count_params, seed_everything

RUN_FIELDS = [
    "config_id", "nb", "activation", "split", "use_bn", "dropout_p", "seed", "num_params",
    "lr", "batch_size", "weight_decay", "epochs_run", "best_epoch", "best_val_acc",
    "best_val_loss", "test_acc", "test_loss", "train_time_sec", "device",
]
ABLATION_FIELDS = RUN_FIELDS + ["input_scale", "init"]


_ZPROV = {}


def _provided_zscore(Y):
    if "X" not in _ZPROV:
        _ZPROV["X"] = load_provided_zscore(Y)
    return _ZPROV["X"]


def config_id(nb, activation, split, use_bn=False, dropout_p=0.0, input_scale="01",
              init="default"):
    cid = f"nb{nb}_{activation}_{split.replace('/', '-')}"
    if use_bn:
        cid += "_bn"
    if dropout_p > 0:
        cid += f"_do{dropout_p:g}"
    if input_scale != "01":
        cid += f"_in{input_scale}"
    if init != "default":
        cid += f"_{init}"
    return cid


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    loss_sum, correct, n = 0.0, 0, 0
    for x, y in loader:
        logits = model(x)
        loss_sum += criterion(logits, y).item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return loss_sum / n, correct / n


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    loss_sum = torch.zeros((), device=next(model.parameters()).device)
    correct = torch.zeros_like(loss_sum)
    n = 0
    for x, y in loader:
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        loss_sum += loss.detach() * len(y)
        correct += (logits.detach().argmax(1) == y).sum()
        n += len(y)
    return loss_sum.item() / n, correct.item() / n


def fit(model, train_loader, val_loader, lr, weight_decay, max_epochs=100,
        min_epochs=30, patience=15, min_delta=1e-4):
    """Adam training with early stopping on val loss (after min_epochs).

    Returns the model restored to the best-val-accuracy checkpoint
    (ties broken by lower val loss), plus the per-epoch history.
    """
    criterion = nn.CrossEntropyLoss()  # LogSoftmax + NLLLoss == Softmax output + categorical CE
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999),
                                 weight_decay=weight_decay)
    hist = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc")}
    best = {"acc": -1.0, "loss": float("inf"), "epoch": 0, "state": None}
    best_val_loss_es, bad_epochs = float("inf"), 0

    for epoch in range(1, max_epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        va_loss, va_acc = evaluate(model, val_loader, criterion)
        for k, v in zip(hist, (tr_loss, tr_acc, va_loss, va_acc)):
            hist[k].append(v)

        if va_acc > best["acc"] or (va_acc == best["acc"] and va_loss < best["loss"]):
            best.update(acc=va_acc, loss=va_loss, epoch=epoch,
                        state=copy.deepcopy(model.state_dict()))

        if va_loss < best_val_loss_es - min_delta:
            best_val_loss_es, bad_epochs = va_loss, 0
        else:
            bad_epochs += 1
        if epoch >= min_epochs and bad_epochs >= patience:
            break

    model.load_state_dict(best["state"])
    return model, hist, {"epochs_run": epoch, "best_epoch": best["epoch"],
                         "best_val_acc": best["acc"], "best_val_loss": best["loss"]}


def run_experiment(X, Y, nb, activation, split, seed, hp, device, use_bn=False,
                   dropout_p=0.0, split_seed=None, evaluate_test=True, input_scale="01",
                   init="default"):
    """One full run: fresh stratified split + seeded init/shuffling -> fit -> test eval."""
    split_seed = seed if split_seed is None else split_seed
    splits = make_stratified_splits(X, Y, *SPLITS[split], seed=split_seed)
    if input_scale == "m1":  # {0,1} -> {-1,+1}, as in the lab's Task 7 scaling option
        splits = tuple((2 * x - 1, y) for x, y in splits)
    elif input_scale == "zprov":  # course-provided z-scored .txt.gz (same images, same split indices)
        splits = make_stratified_splits(_provided_zscore(Y), Y, *SPLITS[split], seed=split_seed)
    elif input_scale == "ztrain":
        splits = zscore_from_train(splits)
    elif input_scale != "01":
        raise ValueError(input_scale)
    seed_everything(seed)
    train_loader, val_loader, test_loader = make_loaders(
        splits, hp["batch_size"], seed, device)
    model = SilhouetteCNN(nb, activation, use_bn=use_bn, dropout_p=dropout_p, init=init).to(device)

    t0 = time.perf_counter()
    model, hist, info = fit(model, train_loader, val_loader, hp["lr"], hp["weight_decay"],
                            max_epochs=hp.get("max_epochs", 100),
                            min_epochs=hp.get("min_epochs", 30),
                            patience=hp.get("patience", 15),
                            min_delta=hp.get("min_delta", 1e-4))
    train_time = time.perf_counter() - t0

    test_loss = test_acc = float("nan")
    if evaluate_test:
        test_loss, test_acc = evaluate(model, test_loader, nn.CrossEntropyLoss())

    row = {
        "config_id": config_id(nb, activation, split, use_bn, dropout_p, input_scale, init),
        "nb": nb, "activation": activation, "split": split, "use_bn": use_bn,
        "dropout_p": dropout_p, "seed": seed, "num_params": count_params(model),
        "lr": hp["lr"], "batch_size": hp["batch_size"], "weight_decay": hp["weight_decay"],
        **info, "test_acc": test_acc, "test_loss": test_loss,
        "train_time_sec": round(train_time, 2), "device": str(device),
        "input_scale": input_scale, "init": init,
    }
    return row, hist
