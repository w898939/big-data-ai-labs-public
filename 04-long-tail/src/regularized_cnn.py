"""六层小型 CNN + Mixup；所有模型均从给定训练图片随机初始化训练。"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
import torch
from torch import nn
from torch.nn import functional as F

from train import ROOT, load_data, seed_everything, write_csv, write_json, validate_submission

OUT = ROOT / "work/round3/cnn"


class RegularizedCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        previous = 3
        for channel in [24, 48, 96]:
            for _ in range(2):
                layers.extend([nn.Conv2d(previous, channel, 3, padding=1, bias=False),
                               nn.BatchNorm2d(channel), nn.ReLU()])
                previous = channel
            layers.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Dropout(0.35),
                                  nn.Linear(96 * 4, 64), nn.ReLU(), nn.Dropout(0.35), nn.Linear(64, 10))

    def forward(self, x):
        return self.head(self.features(x))


def augment(x):
    n = len(x)
    x = torch.where((torch.rand(n) < .5)[:, None, None, None], x.flip(-1), x)
    padded = F.pad(x, (2, 2, 2, 2), mode="reflect").permute(0, 2, 3, 1)
    offset = torch.randint(0, 5, (n, 2))
    row = offset[:, 0, None, None] + torch.arange(32)[None, :, None]
    col = offset[:, 1, None, None] + torch.arange(32)[None, None, :]
    x = padded[torch.arange(n)[:, None, None], row, col].permute(0, 3, 1, 2).contiguous()
    brightness = .9 + .2 * torch.rand(n, 1, 1, 1)
    contrast = .9 + .2 * torch.rand(n, 1, 1, 1)
    mean = x.mean((2, 3), keepdim=True)
    return ((x - mean) * contrast + mean).mul(brightness).clamp(0, 1)


@torch.no_grad()
def predict(model, x, mean, std):
    model.eval()
    result = []
    for start in range(0, len(x), 64):
        batch = x[start:start + 64]
        p = model((batch - mean) / std).softmax(1)
        p_flip = model((batch.flip(-1) - mean) / std).softmax(1)
        result.append((p + p_flip) / 2)
    return torch.cat(result).numpy()


def metric(y, p):
    pred = p.argmax(1)
    return {"macro_f1": float(f1_score(y, pred, labels=list(range(10)), average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(y, pred)),
            "classification_report": classification_report(y, pred, labels=list(range(10)), output_dict=True, zero_division=0)}


def log(value):
    print(value, flush=True)
    with (OUT / "training.log").open("a", encoding="utf-8") as f:
        f.write(value + "\n")


@torch.no_grad()
def recalibrate_batchnorm(model, x, mean, std):
    """Mixup 后用未混合的训练图重估 BN 统计，不使用验证或测试图片。"""
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.reset_running_stats()
            module.momentum = None
            module.train()
    data = torch.cat([x, x.flip(-1)])
    for start in range(0, len(data), 64):
        model((data[start:start + 64] - mean) / std)
    model.eval()


def fit(x, y, ids, out, seed, validation=None, epochs=150):
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    model = RegularizedCNN()
    mean = x.mean((0, 2, 3), keepdim=True)
    std = x.std((0, 2, 3), keepdim=True).clamp_min(1e-6)
    counts = torch.bincount(y, minlength=10).float()
    weight = counts.pow(-.5)
    loss_fn = nn.CrossEntropyLoss(weight=weight / weight.mean())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    started = time.monotonic()
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(y))
        total = 0
        for start in range(0, len(y), 64):
            ix = order[start:start + 64]
            batch = (augment(x[ix]) - mean) / std
            target = y[ix]
            lam = max(float(np.random.beta(.2, .2)), .0)
            perm = torch.randperm(len(ix))
            batch = lam * batch + (1 - lam) * batch[perm]
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            loss = lam * loss_fn(logits, target) + (1 - lam) * loss_fn(logits, target[perm])
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(ix)
        scheduler.step()
        row = {"epoch": epoch, "mixup_weighted_loss": total / len(y),
               "elapsed_seconds": time.monotonic() - started}
        if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
            if validation is not None:
                vx, vy = validation
                score = metric(vy, predict(model, vx, mean, std))
                row.update({"val_macro_f1": score["macro_f1"], "val_accuracy": score["accuracy"]})
            log(out.name + " " + json.dumps(row))
            write_json(out / "history.json", history + [row])
        history.append(row)
    config = {"epochs": epochs, "seed": seed, "mixup_alpha": .2, "weight_power": -.5,
              "lr": .002, "weight_decay": .005, "batch_size": 64, "dropout": .35,
              "architecture": "RegularizedCNN-6conv-24-48-96", "horizontal_flip_tta": True}
    checkpoint = {"state_dict": model.state_dict(), "mean": mean, "std": std, "config": config,
                  "train_image_ids": ids, "pretrained": False}
    torch.save(checkpoint, out / "model_before_bn_recalibration.pt")
    before = None
    if validation is not None:
        before = metric(validation[1], predict(model, validation[0], mean, std))
    recalibrate_batchnorm(model, x, mean, std)
    checkpoint["config"]["batchnorm_recalibration"] = "clean training images and flips only"
    torch.save(checkpoint, out / "model.pt")
    write_json(out / "history.json", history)
    if validation is not None:
        vx, vy = validation
        p = predict(model, vx, mean, std)
        score = metric(vy, p)
        score["before_bn_recalibration"] = before
        write_json(out / "metrics.json", score)
        log(f"RESULT {out.name}: macro_f1={score['macro_f1']:.6f}, accuracy={score['accuracy']:.6f}")
        return p
    return model, mean, std


def cv(x, y, ids):
    oof = np.zeros((378, 10))
    counts = np.zeros(378, dtype=int)
    folds = []
    for number, (ti, vi) in enumerate(StratifiedKFold(3, shuffle=True, random_state=20261117).split(x, y), 1):
        sub = OUT / f"fold{number}"
        write_json(sub / "split.json", {"train_image_ids": [ids[i] for i in ti], "validation_image_ids": [ids[i] for i in vi]})
        p = fit(x[ti], y[ti], [ids[i] for i in ti], sub, 20261116 + number, (x[vi], y[vi].numpy()))
        oof[vi] = p
        counts[vi] += 1
        folds.append(metric(y[vi], p))
    assert np.all(counts == 1)
    score = metric(y, oof)
    score.update({"folds": folds, "evaluation": "3-fold development validation; not official test score"})
    write_json(OUT / "cv_metrics.json", score)
    write_csv(OUT / "oof_predictions.csv", ["image_id", "true_label", "predicted_label"] + [f"prob_{i}" for i in range(10)],
              [[i, int(t), int(p.argmax())] + list(map(float, p)) for i, t, p in zip(ids, y, oof)])
    log(f"CV RESULT macro_f1={score['macro_f1']:.6f}, accuracy={score['accuracy']:.6f}")


def generate(model_path, csv_path):
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model = RegularizedCNN()
    model.load_state_dict(checkpoint["state_dict"])
    x, _, ids = load_data(ROOT / "student_package.zip", "test")
    p = predict(model, x, checkpoint["mean"], checkpoint["std"])
    write_csv(csv_path, ["image_id", "label"], zip(ids, p.argmax(1).tolist()))
    write_csv(csv_path.parent / "test_probabilities.csv", ["image_id"] + [f"prob_{i}" for i in range(10)],
              [[i] + list(map(float, v)) for i, v in zip(ids, p)])
    check = validate_submission(ROOT / "student_package.zip", csv_path)
    write_json(csv_path.parent / "submission_check.json", check)
    log(json.dumps(check))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["holdout", "cv", "full", "predict"])
    parser.add_argument("--model", type=Path, default=OUT / "full/model.pt")
    parser.add_argument("--submission", type=Path, default=OUT / "full/submission_reproduced.csv")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    write_json(OUT / f"{args.stage}_run.json", {"stage": args.stage, "torch": torch.__version__,
               "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "base_source_sha256": hashlib.sha256((ROOT / "src/train.py").read_bytes()).hexdigest(),
               "data_sha256": hashlib.sha256((ROOT / "student_package.zip").read_bytes()).hexdigest(),
               "pretrained": False, "external_training_data": False})
    if args.stage == "predict":
        generate(args.model, args.submission)
        return
    x, y, ids = load_data(ROOT / "student_package.zip", "train")
    if args.stage == "holdout":
        split = json.loads((ROOT / "artifacts/split.json").read_text())
        lookup = {v: i for i, v in enumerate(ids)}
        ti = [lookup[v] for v in split["train_image_ids"]]
        vi = [lookup[v] for v in split["validation_image_ids"]]
        fit(x[ti], y[ti], [ids[i] for i in ti], OUT / "holdout", 20261116, (x[vi], y[vi].numpy()))
    elif args.stage == "cv":
        cv(x, y, ids)
    else:
        fit(x, y, ids, OUT / "full", 20261116)
        generate(OUT / "full/model.pt", OUT / "full/submission.csv")


if __name__ == "__main__":
    main()
