"""从零训练三层 CNN，预测课堂图像分类数据。无需网络或预训练权重。"""
import argparse
import csv
import hashlib
import io
import json
import platform
import random
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
import sklearn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)


def load_data(package, split):
    """读取训练标签或测试模板；不把模板 label 当成测试真值。"""
    with zipfile.ZipFile(package) as z:
        csv_name = "train.csv" if split == "train" else "sample_submission.csv"
        rows = list(csv.DictReader(io.StringIO(z.read(csv_name).decode("utf-8-sig"))))
        ids = [r["image_id"] for r in rows]
        if len(ids) != 378 or len(set(ids)) != len(ids):
            raise ValueError(f"{split}: 图片 ID 数量或唯一性错误")
        images = []
        for image_id in ids:
            with Image.open(io.BytesIO(z.read(f"{split}/{image_id}.png"))) as image:
                if image.size != (32, 32) or image.mode != "RGB":
                    raise ValueError(f"图片格式异常: {image_id}")
                images.append(np.array(image, copy=True))
        x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255
        y = None
        if split == "train":
            y = torch.tensor([int(r["label"]) for r in rows], dtype=torch.long)
            if set(y.tolist()) != set(range(10)):
                raise ValueError("训练标签必须覆盖 0–9")
    return x, y, ids


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        channels = [3, 32, 64, 128]
        for a, b in zip(channels[:-1], channels[1:]):
            blocks.extend([nn.Conv2d(a, b, 3, padding=1, bias=False),
                           nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2)])
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.4),
                                        nn.Linear(128 * 4 * 4, 128), nn.ReLU(),
                                        nn.Dropout(0.4), nn.Linear(128, 10))

    def forward(self, x):
        return self.classifier(self.features(x))


class CompactCNN(SmallCNN):
    """保留三层卷积，用空间平均池化和较小分类层减少过拟合。"""
    def __init__(self):
        super().__init__()
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(2), nn.Flatten(),
                                        nn.Dropout(0.3), nn.Linear(128 * 2 * 2, 64),
                                        nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 10))


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def augment(x):
    # 随机水平翻转及四周补 4 像素后的随机裁剪，仅用于训练批次。
    n = len(x)
    flip = torch.rand(n) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1)
    offsets = torch.randint(0, 9, (n, 2))
    row = offsets[:, 0, None, None] + torch.arange(32)[None, :, None]
    col = offsets[:, 1, None, None] + torch.arange(32)[None, None, :]
    return padded[torch.arange(n)[:, None, None], row, col].permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def predict(model, x, mean, std, batch_size=64):
    model.eval()
    probabilities = []
    for start in range(0, len(x), batch_size):
        probabilities.append(model((x[start:start + batch_size] - mean) / std).softmax(1))
    return torch.cat(probabilities).numpy()


def train_model(x, y, config, output, phase, log, validation=None, train_ids=None):
    seed_everything(config["seed"])
    model = SmallCNN()  # 每个阶段均独立随机初始化；不会载入验证阶段权重。
    mean = x.mean(dim=(0, 2, 3), keepdim=True)
    std = x.std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-6)
    counts = torch.bincount(y, minlength=10).float()
    # 平方根逆频率权重，比完全逆频率温和；只使用当前训练子集标签统计。
    weights = counts.pow(-0.5)
    weights /= weights.mean()
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    history = []
    started = time.monotonic()
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        order = torch.randperm(len(y))
        total_loss, correct = 0.0, 0
        for start in range(0, len(y), config["batch_size"]):
            index = order[start:start + config["batch_size"]]
            batch = (augment(x[index]) - mean) / std
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            loss = loss_fn(logits, y[index])
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(index)
            correct += int((logits.argmax(1) == y[index]).sum())
        scheduler.step()
        row = {"epoch": epoch, "train_weighted_loss": total_loss / len(y),
               "train_augmented_accuracy": correct / len(y),
               "elapsed_seconds": time.monotonic() - started}
        if epoch == 1 or epoch % 10 == 0 or epoch == config["epochs"]:
            if validation is not None:
                vx, vy = validation
                pred = predict(model, vx, mean, std).argmax(1)
                row["val_macro_f1"] = float(f1_score(vy, pred, labels=list(range(10)),
                                                     average="macro", zero_division=0))
                row["val_accuracy"] = float(accuracy_score(vy, pred))
            log(f"{phase}: " + json.dumps(row))
        history.append(row)
        if epoch == 1 or epoch % 10 == 0 or epoch == config["epochs"]:
            write_json(output / f"{phase}_history.json", history)
    checkpoint = {"state_dict": model.state_dict(), "mean": mean, "std": std,
                  "config": config, "architecture": "SmallCNN-3conv-32-64-128",
                  "classes": ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"],
                  "train_image_ids": train_ids, "pretrained": False,
                  "phase": phase, "training_seconds": time.monotonic() - started}
    torch.save(checkpoint, output / ("model.pt" if phase == "full" else "validation_model.pt"))
    return model, mean, std


def validate_submission(package, submission):
    with zipfile.ZipFile(package) as z:
        template = list(csv.DictReader(io.StringIO(z.read("sample_submission.csv").decode("utf-8-sig"))))
    with submission.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["image_id", "label"]:
            raise ValueError("提交字段必须是 image_id,label")
        rows = list(reader)
    ids = [r["image_id"] for r in rows]
    if ids != [r["image_id"] for r in template] or len(set(ids)) != 378:
        raise ValueError("提交图片 ID 缺失、重复或顺序与模板不一致")
    if any(r["label"] not in [str(i) for i in range(10)] for r in rows):
        raise ValueError("预测标签必须为 0–9 的整数")
    return {"valid": True, "rows": len(rows), "unique_ids": len(set(ids)),
            "label_counts": {str(i): sum(r["label"] == str(i) for r in rows) for i in range(10)},
            "sha256": hashlib.sha256(submission.read_bytes()).hexdigest()}


def run(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    work = ROOT / "work"
    work.mkdir(exist_ok=True)
    log_path = work / "training.log"
    def log(message):
        print(message, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(message + "\n")
    torch.set_num_threads(args.threads)
    config = {"seed": args.seed, "epochs": args.epochs, "batch_size": 64, "lr": 0.002,
              "validation_fraction": 0.25, "threads": args.threads}
    provenance = {"config": config, "torch": torch.__version__, "numpy": np.__version__,
                  "sklearn": sklearn.__version__, "python": platform.python_version(),
                  "device": "cpu", "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "data_sha256": hashlib.sha256(args.package.read_bytes()).hexdigest(),
                  "pretrained": False, "external_training_data": False}
    write_json(output / "run_config.json", provenance)
    write_json(work / "status.json", {"status": "training", "phase": "validation"})
    x, y, ids = load_data(args.package, "train")
    indices = np.arange(len(y))
    ti, vi = train_test_split(indices, test_size=config["validation_fraction"],
                              random_state=args.seed, stratify=y.numpy())
    if set(ti) & set(vi) or set(ti) | set(vi) != set(indices):
        raise ValueError("训练验证划分不满足互斥完整性")
    write_json(output / "split.json", {"seed": args.seed,
               "train_image_ids": [ids[i] for i in ti], "validation_image_ids": [ids[i] for i in vi],
               "train_class_counts": np.bincount(y[ti], minlength=10).tolist(),
               "validation_class_counts": np.bincount(y[vi], minlength=10).tolist()})
    log("RUN " + json.dumps(provenance))
    log(f"validation split: train={len(ti)}, validation={len(vi)}; epochs fixed in advance")
    model, mean, std = train_model(x[ti], y[ti], config, output, "validation", log,
                                   validation=(x[vi], y[vi].numpy()), train_ids=[ids[i] for i in ti])
    probs = predict(model, x[vi], mean, std)
    pred = probs.argmax(1)
    report = classification_report(y[vi], pred, labels=list(range(10)),
                                   target_names=[str(i) for i in range(10)], output_dict=True, zero_division=0)
    metrics = {"evaluation": "fixed stratified holdout, not hidden test",
               "train_count": len(ti), "validation_count": len(vi),
               "epochs": args.epochs, "macro_f1": float(f1_score(y[vi], pred, labels=list(range(10)), average="macro", zero_division=0)),
               "accuracy": float(accuracy_score(y[vi], pred)), "classification_report": report,
               "majority_baseline_macro_f1": float(f1_score(y[vi], np.full(len(vi), int(y[ti].bincount().argmax())),
                    labels=list(range(10)), average="macro", zero_division=0)),
               "limitation": "少数类验证样本仅2–3张，单次划分分数有较大波动；不是测试成绩。"}
    write_json(output / "validation.json", metrics)
    write_csv(output / "validation_predictions.csv", ["image_id", "true_label", "predicted_label"] + [f"prob_{i}" for i in range(10)],
              [[ids[i], int(y[i]), int(p)] + list(map(float, pr)) for i, p, pr in zip(vi, pred, probs)])
    cm = confusion_matrix(y[vi], pred, labels=list(range(10)))
    write_csv(output / "confusion_matrix.csv", ["true_label"] + [str(i) for i in range(10)],
              [[i] + cm[i].tolist() for i in range(10)])
    log("VALIDATION " + json.dumps(metrics, ensure_ascii=False))
    write_json(work / "status.json", {"status": "training", "phase": "full", "validation_macro_f1": metrics["macro_f1"]})
    model, mean, std = train_model(x, y, config, output, "full", log, train_ids=ids)
    tx, _, test_ids = load_data(args.package, "test")
    test_probs = predict(model, tx, mean, std)
    write_csv(output / "test_probabilities.csv", ["image_id"] + [f"prob_{i}" for i in range(10)],
              [[i] + list(map(float, p)) for i, p in zip(test_ids, test_probs)])
    submission = args.submission
    write_csv(submission, ["image_id", "label"], zip(test_ids, test_probs.argmax(1).tolist()))
    check = validate_submission(args.package, submission)
    write_json(output / "submission_check.json", check)
    write_json(work / "status.json", {"status": "trained", "validation_macro_f1": metrics["macro_f1"],
               "submission_check": check, "next": "fresh-process inference and final review"})
    log("SUBMISSION " + json.dumps(check))


def infer(args):
    torch.set_num_threads(args.threads)
    # 仅加载本项目自身产生、可信的 checkpoint。
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=True)
    model = CompactCNN() if checkpoint["architecture"] == "CompactCNN-3conv-32-64-128" else SmallCNN()
    model.load_state_dict(checkpoint["state_dict"])
    x, _, ids = load_data(args.package, "test")
    probs = predict(model, x, checkpoint["mean"], checkpoint["std"])
    write_csv(args.submission, ["image_id", "label"], zip(ids, probs.argmax(1).tolist()))
    print(json.dumps(validate_submission(args.package, args.submission), ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "predict", "check", "benchmark"])
    parser.add_argument("--package", type=Path, default=ROOT / "student_package.zip")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts/model.pt")
    parser.add_argument("--submission", type=Path, default=ROOT / "submission.csv")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261116)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("epochs 和 threads 必须大于 0")
    if args.command == "run":
        run(args)
    elif args.command == "predict":
        infer(args)
    elif args.command == "check":
        print(json.dumps(validate_submission(args.package, args.submission), ensure_ascii=False))
    else:
        torch.set_num_threads(args.threads)
        x, y, _ = load_data(args.package, "train")
        seed_everything(args.seed)
        model = SmallCNN()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
        started = time.monotonic()
        for _ in range(3):
            for start in range(0, len(y), 64):
                optimizer.zero_grad(set_to_none=True)
                nn.functional.cross_entropy(model(augment(x[start:start + 64])), y[start:start + 64]).backward()
                optimizer.step()
        print(json.dumps({"seconds_per_epoch": (time.monotonic() - started) / 3,
                          "parameters": sum(p.numel() for p in model.parameters())}))


if __name__ == "__main__":
    main()
