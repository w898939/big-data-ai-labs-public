"""保持三层 CNN 不变，比较常规类别平衡策略；仅训练提供的数据。"""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
import torch
from torch import nn

from train import (ROOT, SmallCNN, CompactCNN, augment, load_data, predict, seed_everything,
                   validate_submission, write_csv, write_json)

EXPERIMENT = ROOT / "work/improvement"


def log(message):
    print(message, flush=True)
    with (EXPERIMENT / "training.log").open("a", encoding="utf-8") as f:
        f.write(message + "\n")


def scores(y, pred):
    return {"macro_f1": float(f1_score(y, pred, labels=list(range(10)), average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(y, pred)),
            "classification_report": classification_report(y, pred, labels=list(range(10)),
                output_dict=True, zero_division=0)}


def fit(x, y, mode, out, seed=20261116, epochs=100, validation=None, image_ids=None):
    """各次训练独立初始化；baseline=sqrt 权重，weighted=逆频率权重，balanced=均衡采样。"""
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    model = CompactCNN() if mode == "compact" else SmallCNN()
    mean = x.mean((0, 2, 3), keepdim=True)
    std = x.std((0, 2, 3), keepdim=True).clamp_min(1e-6)
    count = torch.bincount(y, minlength=10).float()
    if mode == "balanced":
        loss_fn = nn.CrossEntropyLoss()
    else:
        weight = count.pow(-0.5 if mode in ["baseline", "compact"] else -1.0)
        loss_fn = nn.CrossEntropyLoss(weight=weight / weight.mean())
    decay = 0.01 if mode == "compact" else 0.001
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    started = time.monotonic()
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        if mode == "balanced":
            # 有放回采样，各类期望抽到的次数相同；不再叠加类别加权损失。
            order = torch.multinomial(1 / count[y], len(y), replacement=True)
        else:
            order = torch.randperm(len(y))
        total, correct = 0.0, 0
        for start in range(0, len(y), 64):
            ix = order[start:start + 64]
            optimizer.zero_grad(set_to_none=True)
            logits = model((augment(x[ix]) - mean) / std)
            loss = loss_fn(logits, y[ix])
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(ix)
            correct += int((logits.argmax(1) == y[ix]).sum())
        scheduler.step()
        row = {"epoch": epoch, "train_loss": total / len(y),
               "train_augmented_accuracy": correct / len(y), "elapsed_seconds": time.monotonic() - started}
        if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
            if validation is not None:
                vx, vy = validation
                vp = predict(model, vx, mean, std).argmax(1)
                row.update({"val_macro_f1": scores(vy, vp)["macro_f1"], "val_accuracy": float(accuracy_score(vy, vp))})
            log(f"{out.name} {mode} " + json.dumps(row))
        history.append(row)
    config = {"mode": mode, "seed": seed, "epochs": epochs, "batch_size": 64, "lr": 0.002,
              "weight_decay": decay, "threads": torch.get_num_threads()}
    torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std,
                "config": config, "architecture": "CompactCNN-3conv-32-64-128" if mode == "compact" else "SmallCNN-3conv-32-64-128",
                "classes": ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"],
                "train_image_ids": image_ids, "pretrained": False,
                "training_seconds": time.monotonic() - started}, out / "model.pt")
    write_json(out / "history.json", history)
    if validation is not None:
        vx, vy = validation
        probs = predict(model, vx, mean, std)
        metrics = scores(vy, probs.argmax(1))
        write_json(out / "metrics.json", metrics)
        log(f"RESULT {out.name} {mode}: macro_f1={metrics['macro_f1']:.6f} accuracy={metrics['accuracy']:.6f}")
        return model, mean, std, probs
    return model, mean, std, None


def candidates(x, y, ids):
    split = json.loads((ROOT / "artifacts/split.json").read_text())
    lookup = {s: i for i, s in enumerate(ids)}
    ti = np.array([lookup[i] for i in split["train_image_ids"]])
    vi = np.array([lookup[i] for i in split["validation_image_ids"]])
    results = {"baseline": json.loads((ROOT / "artifacts/validation.json").read_text())}
    for mode in ["compact"]:
        _, _, _, probs = fit(x[ti], y[ti], mode, EXPERIMENT / f"holdout_{mode}",
                             validation=(x[vi], y[vi].numpy()), image_ids=[ids[i] for i in ti])
        results[mode] = scores(y[vi], probs.argmax(1))
        write_csv(EXPERIMENT / f"holdout_{mode}/predictions.csv", ["image_id", "true_label", "predicted_label"],
                  [[ids[i], int(y[i]), int(p)] for i, p in zip(vi, probs.argmax(1))])
    write_json(EXPERIMENT / "holdout_comparison.json", results)


def cross_validate(x, y, ids, mode):
    folds = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=20261117).split(np.arange(len(y)), y))
    results = {}
    for method in ["baseline", mode]:
        out = EXPERIMENT / f"cv_{method}"
        if method == "baseline" and (out / "metrics.json").exists():
            results[method] = json.loads((out / "metrics.json").read_text())
            log("REUSE previously executed baseline CV (same data, split, seed, training); not a new training run")
            continue
        oof = np.zeros((len(y), 10))
        seen = np.zeros(len(y), dtype=int)
        fold_scores = []
        for number, (ti, vi) in enumerate(folds, 1):
            if set(ti) & set(vi):
                raise ValueError("训练验证交叉")
            sub = out / f"fold{number}"
            write_json(sub / "split.json", {"train_image_ids": [ids[i] for i in ti],
                       "validation_image_ids": [ids[i] for i in vi]})
            _, _, _, probs = fit(x[ti], y[ti], method, sub, seed=20261116 + number,
                                  validation=(x[vi], y[vi].numpy()), image_ids=[ids[i] for i in ti])
            oof[vi] = probs
            seen[vi] += 1
            fold_scores.append(scores(y[vi], probs.argmax(1)))
        assert np.all(seen == 1)
        metrics = scores(y, oof.argmax(1))
        metrics.update({"fold_scores": fold_scores, "fold_macro_f1_mean": float(np.mean([s["macro_f1"] for s in fold_scores])),
                        "fold_macro_f1_std": float(np.std([s["macro_f1"] for s in fold_scores])),
                        "evaluation": "3-fold out-of-fold development validation; not independent hidden test"})
        results[method] = metrics
        write_json(out / "metrics.json", metrics)
        write_csv(out / "oof_predictions.csv", ["image_id", "true_label", "predicted_label"] + [f"prob_{i}" for i in range(10)],
                  [[ids[i], int(y[i]), int(p)] + list(map(float, pr)) for i, (p, pr) in enumerate(zip(oof.argmax(1), oof))])
        cm = confusion_matrix(y, oof.argmax(1), labels=list(range(10)))
        write_csv(out / "confusion_matrix.csv", ["true_label"] + list(range(10)), [[i] + cm[i].tolist() for i in range(10)])
        write_json(EXPERIMENT / "cv_comparison.json", results)
        log(f"CV {method}: macro_f1={metrics['macro_f1']:.6f} accuracy={metrics['accuracy']:.6f}")


def final(x, y, ids, mode):
    # 新结果先写入候选文件，核验后再决定是否替换正式提交。
    out = EXPERIMENT / f"full_{mode}"
    model, mean, std, _ = fit(x, y, mode, out, image_ids=ids)
    tx, _, test_ids = load_data(ROOT / "student_package.zip", "test")
    probs = predict(model, tx, mean, std)
    write_csv(out / "submission.csv", ["image_id", "label"], zip(test_ids, probs.argmax(1).tolist()))
    write_csv(out / "test_probabilities.csv", ["image_id"] + [f"prob_{i}" for i in range(10)],
              [[i] + list(map(float, p)) for i, p in zip(test_ids, probs)])
    write_json(out / "submission_check.json", validate_submission(ROOT / "student_package.zip", out / "submission.csv"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["candidates", "cv", "final"])
    p.add_argument("--mode", choices=["weighted", "balanced", "compact"], default="compact")
    args = p.parse_args()
    EXPERIMENT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    x, y, ids = load_data(ROOT / "student_package.zip", "train")
    write_json(EXPERIMENT / f"{args.stage}_run.json", {"stage": args.stage, "mode": args.mode,
               "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "base_source_sha256": hashlib.sha256((ROOT / "src/train.py").read_bytes()).hexdigest(),
               "data_sha256": hashlib.sha256((ROOT / "student_package.zip").read_bytes()).hexdigest(),
               "torch": torch.__version__, "numpy": np.__version__, "pretrained": False,
               "external_training_data": False})
    if args.stage == "candidates":
        candidates(x, y, ids)
    elif args.stage == "cv":
        cross_validate(x, y, ids, args.mode)
    else:
        final(x, y, ids, args.mode)


if __name__ == "__main__":
    main()
