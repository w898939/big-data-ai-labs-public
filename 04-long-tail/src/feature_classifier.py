"""仅用作业训练图训练 HOG/颜色特征 + SVM，无预训练权重或外部数据。"""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import skimage
from skimage.feature import hog
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from train import ROOT, load_data, write_csv, write_json, validate_submission

OUT = ROOT / "work/round3/features"


def features(images):
    blocks = []
    for x in images:
        gradients = [hog(x, orientations=9, pixels_per_cell=(cell, cell),
                         cells_per_block=(2, 2), channel_axis=-1, block_norm="L2-Hys")
                     for cell in (4, 8)]
        # 8×8 网格均值保留颜色与位置；4×4 网格标准差补充纹理强弱。
        color = x.reshape(8, 4, 8, 4, 3).mean((1, 3)).flatten()
        texture = x.reshape(4, 8, 4, 8, 3).std((1, 3)).flatten()
        groups = gradients + [color, texture]
        blocks.append(np.concatenate(groups))
    sizes = [len(g) for g in groups]
    multipliers = np.concatenate([np.full(n, w / np.sqrt(n)) for n, w in zip(sizes, [1, 1, 1, 0.5])])
    return np.array(blocks), multipliers


def fit(x, y, c, weight, multipliers):
    scaler = StandardScaler().fit(x)
    model = SVC(C=c, kernel="rbf", gamma="scale", class_weight=weight,
                probability=True, random_state=20261118, cache_size=256)
    model.fit(scaler.transform(x) * multipliers, y)
    return {"scaler": scaler, "svm": model, "multipliers": multipliers,
            "C": c, "class_weight": weight, "pretrained": False}


def probabilities(bundle, x):
    return bundle["svm"].predict_proba(bundle["scaler"].transform(x) * bundle["multipliers"])


def metric(y, p):
    pred = p.argmax(1)
    return {"macro_f1": float(f1_score(y, pred, labels=list(range(10)), average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(y, pred)),
            "classification_report": classification_report(y, pred, labels=list(range(10)), output_dict=True, zero_division=0)}


def cross_validate():
    tensor, target, ids = load_data(ROOT / "student_package.zip", "train")
    images = tensor.permute(0, 2, 3, 1).numpy()
    x, scale = features(images)
    flipped, _ = features(images[:, :, ::-1].copy())
    y = target.numpy()
    folds = list(StratifiedKFold(3, shuffle=True, random_state=20261117).split(x, y))
    results = {}
    for c, weight in [(1.0, "balanced"), (10.0, "balanced"), (10.0, None)]:
        name = f"C{c:g}_{weight or 'unweighted'}"
        out = OUT / name
        out.mkdir(parents=True, exist_ok=True)
        oof = np.zeros((378, 10))
        fold_metrics = []
        started = time.monotonic()
        for number, (ti, vi) in enumerate(folds, 1):
            assert not set(ti) & set(vi)
            train_x = np.concatenate([x[ti], flipped[ti]])
            train_y = np.concatenate([y[ti], y[ti]])
            bundle = fit(train_x, train_y, c, weight, scale)
            p = (probabilities(bundle, x[vi]) + probabilities(bundle, flipped[vi])) / 2
            oof[vi] = p
            score = metric(y[vi], p)
            fold_metrics.append(score)
            write_json(out / f"fold{number}_split.json", {"train_image_ids": [ids[i] for i in ti],
                "validation_image_ids": [ids[i] for i in vi]})
            joblib.dump(bundle, out / f"fold{number}.joblib")
            print(json.dumps({"method": name, "fold": number, "macro_f1": score["macro_f1"],
                "accuracy": score["accuracy"], "seconds": time.monotonic() - started}), flush=True)
        score = metric(y, oof)
        score.update({"folds": fold_metrics, "C": c, "class_weight": weight,
                      "evaluation": "3-fold development OOF; not teacher test score"})
        write_json(out / "metrics.json", score)
        write_csv(out / "oof_predictions.csv", ["image_id", "true_label", "predicted_label"] + [f"prob_{i}" for i in range(10)],
                  [[i, int(t), int(p.argmax())] + list(map(float, p)) for i, t, p in zip(ids, y, oof)])
        results[name] = score
        write_json(OUT / "comparison.json", results)
        print(f"RESULT {name}: macro_f1={score['macro_f1']:.6f}, accuracy={score['accuracy']:.6f}", flush=True)


def full(c, weight):
    images, y, ids = load_data(ROOT / "student_package.zip", "train")
    arrays = images.permute(0, 2, 3, 1).numpy()
    x, scale = features(arrays)
    flipped, _ = features(arrays[:, :, ::-1].copy())
    bundle = fit(np.concatenate([x, flipped]), np.tile(y.numpy(), 2), c, weight, scale)
    bundle["train_image_ids"] = ids
    out = OUT / "full"
    out.mkdir(exist_ok=True)
    joblib.dump(bundle, out / "model.joblib")
    generate(out / "model.joblib", out / "submission.csv")


def generate(model_path, csv_path):
    bundle = joblib.load(model_path)  # 只读取本项目产生的可信模型。
    images, _, ids = load_data(ROOT / "student_package.zip", "test")
    images = images.permute(0, 2, 3, 1).numpy()
    x, _ = features(images)
    flipped, _ = features(images[:, :, ::-1].copy())
    p = (probabilities(bundle, x) + probabilities(bundle, flipped)) / 2
    write_csv(csv_path, ["image_id", "label"], zip(ids, p.argmax(1).tolist()))
    write_csv(csv_path.parent / "probabilities.csv", ["image_id"] + [f"prob_{i}" for i in range(10)],
              [[i] + list(map(float, v)) for i, v in zip(ids, p)])
    print(json.dumps(validate_submission(ROOT / "student_package.zip", csv_path)), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["cv", "full", "predict"])
    p.add_argument("--C", type=float, default=10)
    p.add_argument("--weight", choices=["balanced", "none"], default="balanced")
    p.add_argument("--model", type=Path, default=OUT / "full/model.joblib")
    p.add_argument("--submission", type=Path, default=OUT / "full/submission_reproduced.csv")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / f"{args.stage}_run.json", {"stage": args.stage, "C": args.C,
               "weight": args.weight, "skimage": skimage.__version__,
               "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "data_sha256": hashlib.sha256((ROOT / "student_package.zip").read_bytes()).hexdigest(),
               "pretrained": False, "external_training_data": False})
    if args.stage == "cv":
        cross_validate()
    elif args.stage == "full":
        full(args.C, None if args.weight == "none" else args.weight)
    else:
        generate(args.model, args.submission)


if __name__ == "__main__":
    main()
