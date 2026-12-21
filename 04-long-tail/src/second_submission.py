"""第二次提交候选：三种从零训练的分类器等权平均，再温和修正类别先验。"""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import torch

from train import ROOT, CompactCNN, load_data, predict as compact_predict, write_csv, write_json, validate_submission
from regularized_cnn import RegularizedCNN, predict as regularized_predict
from feature_classifier import features, probabilities

OUT = ROOT / "artifacts_second_submission"
OOF_SOURCES = ["work/improvement/cv_compact/oof_predictions.csv",
               "work/round3/cnn/oof_predictions.csv",
               "work/round3/features/C10_balanced/oof_predictions.csv"]


def validate():
    OUT.mkdir(exist_ok=True)
    _, target, ids = load_data(ROOT / "student_package.zip", "train")
    y = target.numpy()
    lookup = {v: i for i, v in enumerate(ids)}
    inputs = []
    for name in OOF_SOURCES:
        rows = list(csv.DictReader((ROOT / name).open()))
        assert [v["image_id"] for v in rows] == ids
        assert [int(v["true_label"]) for v in rows] == y.tolist()
        inputs.append(np.array([[float(v[f"prob_{i}"]) for i in range(10)] for v in rows]))
    raw = np.mean(inputs, axis=0)
    corrected = np.zeros_like(raw)
    seen = np.zeros(378, dtype=int)
    folds = []
    for number in range(1, 4):
        split = json.loads((ROOT / f"work/round3/cnn/fold{number}/split.json").read_text())
        ti = [lookup[i] for i in split["train_image_ids"]]
        vi = [lookup[i] for i in split["validation_image_ids"]]
        assert not set(ti) & set(vi)
        for name in [f"work/improvement/cv_compact/fold{number}/split.json",
                     f"work/round3/features/C10_balanced/fold{number}_split.json"]:
            other = json.loads((ROOT / name).read_text())
            assert set(other["train_image_ids"]) == set(split["train_image_ids"])
            assert set(other["validation_image_ids"]) == set(split["validation_image_ids"])
        prior = np.bincount(y[ti], minlength=10) / len(ti)
        corrected[vi] = raw[vi] / prior ** .25
        seen[vi] += 1
        folds.append({"fold": number, "macro_f1": float(f1_score(y[vi], corrected[vi].argmax(1), average="macro", zero_division=0)),
                      "training_prior": prior.tolist()})
    assert np.all(seen == 1)
    corrected /= corrected.sum(1, keepdims=True)
    pred = corrected.argmax(1)
    metrics = {"macro_f1": float(f1_score(y, pred, labels=list(range(10)), average="macro", zero_division=0)),
               "accuracy": float(accuracy_score(y, pred)), "folds": folds,
               "classification_report": classification_report(y, pred, labels=list(range(10)), output_dict=True, zero_division=0),
               "evaluation": "development OOF used for model selection; not independent teacher test score",
               "prior_from_training_part_only": True, "fusion_weights": [1/3, 1/3, 1/3], "prior_correction_alpha": .25,
               "source_files": OOF_SOURCES,
               "source_hashes": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in OOF_SOURCES}}
    write_json(OUT / "validation.json", metrics)
    write_csv(OUT / "oof_predictions.csv", ["image_id", "true_label", "predicted_label"] + [f"prob_{i}" for i in range(10)],
              [[i, int(t), int(p.argmax())] + list(map(float, p)) for i, t, p in zip(ids, y, corrected)])
    write_csv(OUT / "oof_raw_probabilities.csv", ["image_id"] + [f"prob_{i}" for i in range(10)],
              [[i] + list(map(float, p)) for i, p in zip(ids, raw)])
    cm = confusion_matrix(y, pred, labels=list(range(10)))
    write_csv(OUT / "confusion_matrix.csv", ["true_label"] + list(range(10)), [[i] + cm[i].tolist() for i in range(10)])
    print(json.dumps({"macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"], "folds": folds}), flush=True)


def assemble():
    OUT.mkdir(exist_ok=True)
    _, target, ids = load_data(ROOT / "student_package.zip", "train")
    sources = {"compact.pt": ROOT / "artifacts_improved/model.pt",
               "regularized.pt": ROOT / "work/round3/cnn/full/model.pt",
               "features.joblib": ROOT / "work/round3/features/full/model.joblib"}
    for name, path in sources.items():
        model = joblib.load(path) if name.endswith("joblib") else torch.load(path, map_location="cpu", weights_only=True)
        assert model["train_image_ids"] == ids and not model["pretrained"]
        shutil.copy2(path, OUT / name)
    manifest = {"models": list(sources), "weights": [1/3, 1/3, 1/3],
                "prior": (np.bincount(target, minlength=10) / 378).tolist(),
                "prior_correction_alpha": .25, "train_image_ids": ids,
                "pretrained": False, "external_training_data": False,
                "compact_model_reused": "Previously trained full compact model, not a new training call",
                "model_hashes": {name: hashlib.sha256((OUT / name).read_bytes()).hexdigest() for name in sources},
                "source_hashes": {name: hashlib.sha256((ROOT / "src" / name).read_bytes()).hexdigest()
                                  for name in ["train.py", "regularized_cnn.py", "feature_classifier.py", "second_submission.py"]},
                "data_sha256": hashlib.sha256((ROOT / "student_package.zip").read_bytes()).hexdigest()}
    write_json(OUT / "manifest.json", manifest)
    print("Assembled three models trained only on the provided 378 images.", flush=True)


def generate(submission):
    manifest = json.loads((OUT / "manifest.json").read_text())
    for name, expected in manifest["model_hashes"].items():
        assert hashlib.sha256((OUT / name).read_bytes()).hexdigest() == expected
    x, _, ids = load_data(ROOT / "student_package.zip", "test")
    ck = torch.load(OUT / "compact.pt", map_location="cpu", weights_only=True)
    model = CompactCNN(); model.load_state_dict(ck["state_dict"])
    first = compact_predict(model, x, ck["mean"], ck["std"])
    ck = torch.load(OUT / "regularized.pt", map_location="cpu", weights_only=True)
    model = RegularizedCNN(); model.load_state_dict(ck["state_dict"])
    second = regularized_predict(model, x, ck["mean"], ck["std"])
    # 仅加载本项目训练并保存的可信 joblib 模型。
    feature_model = joblib.load(OUT / "features.joblib")
    images = x.permute(0, 2, 3, 1).numpy()
    f, _ = features(images); flipped, _ = features(images[:, :, ::-1].copy())
    third = (probabilities(feature_model, f) + probabilities(feature_model, flipped)) / 2
    raw = sum(w * p for w, p in zip(manifest["weights"], [first, second, third]))
    corrected = raw / np.array(manifest["prior"]) ** manifest["prior_correction_alpha"]
    corrected /= corrected.sum(1, keepdims=True)
    write_csv(submission, ["image_id", "label"], zip(ids, corrected.argmax(1).tolist()))
    write_csv(OUT / "test_raw_probabilities.csv", ["image_id"] + [f"prob_{i}" for i in range(10)],
              [[i] + list(map(float, p)) for i, p in zip(ids, raw)])
    write_csv(OUT / "test_probabilities.csv", ["image_id"] + [f"prob_{i}" for i in range(10)],
              [[i] + list(map(float, p)) for i, p in zip(ids, corrected)])
    check = validate_submission(ROOT / "student_package.zip", submission)
    write_json(OUT / "submission_check.json", check)
    print(json.dumps(check), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["validate", "assemble", "predict"])
    p.add_argument("--submission", type=Path, default=ROOT / "submission.csv")
    args = p.parse_args()
    torch.set_num_threads(4)
    if args.stage == "validate":
        validate()
    elif args.stage == "assemble":
        assemble()
    else:
        generate(args.submission)


if __name__ == "__main__":
    main()
