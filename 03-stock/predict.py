"""Predict day-10 price intervals from the supplied nine-day OHLC windows."""

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SEED = 42
TARGET_COVERAGE = 0.95
PRICE_FLOOR = 0.000001
EPS = 1e-12
REFERENCE = {"MAE": 1.104245, "MAPE_percent": 1.127963,
             "WSMAPE_percent": 39.065748}
INPUT_COLUMNS = ["sample_id"] + [
    f"day{day}_{field}"
    for day in range(1, 10)
    for field in ("open", "high", "low", "close", "midpoint")
]
TARGET_COLUMNS = ["target_low", "target_high", "target_midpoint"]
SUBMISSION_COLUMNS = ["sample_id", "pred_low", "pred_high"]


def check_prices(frame, is_training=False):
    expected = INPUT_COLUMNS + (TARGET_COLUMNS if is_training else [])
    if list(frame.columns) != expected:
        raise ValueError("Input column names/order differ from the supplied schema")
    if frame.empty or frame.isna().any().any():
        raise ValueError("Input is empty or contains missing values")
    if not frame.sample_id.is_unique or frame.sample_id.astype(str).str.strip().eq("").any():
        raise ValueError("Sample IDs must be nonempty and unique")
    values = frame.drop(columns="sample_id").to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Prices must be finite and positive")
    for day in range(1, 10):
        high = frame[f"day{day}_high"].to_numpy()
        low = frame[f"day{day}_low"].to_numpy()
        for field in ("open", "close"):
            price = frame[f"day{day}_{field}"].to_numpy()
            if ((low > price + 1e-6) | (price > high + 1e-6)).any():
                raise ValueError(f"Invalid OHLC ordering on day {day}")
        if not np.allclose(frame[f"day{day}_midpoint"], (low + high) / 2,
                           rtol=0, atol=1e-6):
            raise ValueError(f"Invalid midpoint on day {day}")
    if is_training:
        if (frame.target_low > frame.target_high).any():
            raise ValueError("Target low exceeds target high")
        if not np.allclose(frame.target_midpoint,
                           (frame.target_low + frame.target_high) / 2,
                           rtol=0, atol=1e-6):
            raise ValueError("Invalid target midpoint")


def center_and_scale(frame):
    """Last close for center; nine-day average true range for scale."""
    high = frame[[f"day{d}_high" for d in range(1, 10)]].to_numpy(float)
    low = frame[[f"day{d}_low" for d in range(1, 10)]].to_numpy(float)
    close = frame[[f"day{d}_close" for d in range(1, 10)]].to_numpy(float)
    true_range = high - low
    # Day 1 has no preceding close in the input, so use its high-low range.
    true_range[:, 1:] = np.maximum.reduce([
        true_range[:, 1:],
        np.abs(high[:, 1:] - close[:, :-1]),
        np.abs(low[:, 1:] - close[:, :-1]),
    ])
    center = close[:, -1]
    scale = np.maximum(true_range.mean(axis=1), center * 1e-6)
    return center, scale


def calibrate(frame):
    center, scale = center_and_scale(frame)
    scores = np.maximum(center - frame.target_low.to_numpy(),
                        frame.target_high.to_numpy() - center) / scale
    rank = math.ceil((len(scores) + 1) * TARGET_COVERAGE)
    if rank > len(scores):
        raise ValueError("Too few calibration rows for a finite 95% quantile")
    multiplier = float(np.sort(scores)[rank - 1])
    return max(multiplier, EPS), rank


def predict(frame, multiplier):
    center, scale = center_and_scale(frame)
    low = np.maximum(PRICE_FLOOR, center - multiplier * scale)
    high = center + multiplier * scale
    # Match the decimal precision of the supplied data and actual submission.
    return np.round(low, 6), np.round(high, 6)


def evaluate(frame, pred_low, pred_high):
    low = frame.target_low.to_numpy()
    high = frame.target_high.to_numpy()
    midpoint = (low + high) / 2
    predicted_midpoint = (pred_low + pred_high) / 2
    width = high - low
    predicted_width = pred_high - pred_low
    mae = float(np.abs(midpoint - predicted_midpoint).mean())
    mape = float(100 * (np.abs(midpoint - predicted_midpoint) / midpoint).mean())
    covered = (pred_low <= low) & (high <= pred_high)
    picp = float(100 * covered.mean())
    wsmape = float(100 * (2 * np.abs(predicted_width - width)
                         / (predicted_width + width + EPS)).mean())
    score = 0.0
    if picp >= 90:
        score = float(100 * (REFERENCE["MAE"] / max(mae, EPS)) ** 0.35
                      * (REFERENCE["MAPE_percent"] / max(mape, EPS)) ** 0.15
                      * (min(picp, 95) / 95) ** 0.35
                      * (REFERENCE["WSMAPE_percent"] / max(wsmape, EPS)) ** 0.15)
    return {"MAE": mae, "MAPE_percent": mape, "PICP_percent": picp,
            "WSMAPE_percent": wsmape, "Score": score,
            "covered_rows": int(covered.sum()), "total_rows": len(frame)}


def verify_submission(path, template):
    saved = pd.read_csv(path)
    if list(saved.columns) != SUBMISSION_COLUMNS:
        raise ValueError("Submission columns differ from the template")
    if not saved.sample_id.equals(template.sample_id):
        raise ValueError("Submission IDs/order differ from the template")
    prices = saved[["pred_low", "pred_high"]].to_numpy(float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Invalid prediction prices")
    if (saved.pred_low > saved.pred_high).any():
        raise ValueError("Predicted low exceeds predicted high")
    return saved


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                               allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path,
                        default=ROOT / "materials" / "student_release")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "submission")
    parser.add_argument("--evidence-dir", type=Path, default=ROOT / "validation")
    args = parser.parse_args()
    train = pd.read_csv(args.data_dir / "train.csv")
    test = pd.read_csv(args.data_dir / "test.csv")
    template = pd.read_csv(args.data_dir / "sample_submission.csv")
    check_prices(train, is_training=True)
    check_prices(test)
    if set(train.sample_id) & set(test.sample_id):
        raise ValueError("Train and test sample IDs overlap")
    if list(template.columns) != SUBMISSION_COLUMNS or not template.sample_id.is_unique:
        raise ValueError("Invalid submission template")
    if set(test.sample_id) != set(template.sample_id):
        raise ValueError("Test and template IDs do not match")
    test = test.set_index("sample_id").loc[template.sample_id].reset_index()
    combined = pd.concat([train[INPUT_COLUMNS], test], ignore_index=True)
    if combined.drop(columns="sample_id").duplicated().any():
        raise ValueError("Duplicate input windows require investigation")

    # The center/scale rule is fixed before validation; only q uses labels.
    indices = np.random.default_rng(SEED).permutation(len(train))
    split = int(0.7 * len(train))
    calibration = train.iloc[indices[:split]]
    validation = train.iloc[indices[split:]]
    validation_q, validation_rank = calibrate(calibration)
    val_low, val_high = predict(validation, validation_q)
    metrics = evaluate(validation, val_low, val_high)
    baseline = evaluate(validation, validation.day9_low.to_numpy(),
                        validation.day9_high.to_numpy())

    # Recalibrate the unchanged rule on all labeled rows for final prediction.
    final_q, final_rank = calibrate(train)
    pred_low, pred_high = predict(test, final_q)
    submission = pd.DataFrame({"sample_id": template.sample_id,
                               "pred_low": pred_low, "pred_high": pred_high})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.evidence_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "sample_submission.csv"
    submission.to_csv(output, index=False, float_format="%.6f", encoding="utf-8-sig")
    saved = verify_submission(output, template)

    details = validation[["sample_id", "target_low", "target_high"]].copy()
    details["pred_low"] = val_low
    details["pred_high"] = val_high
    details["covered"] = ((val_low <= validation.target_low.to_numpy())
                           & (validation.target_high.to_numpy() <= val_high))
    details.to_csv(args.evidence_dir / "holdout_predictions.csv", index=False,
                   float_format="%.6f", encoding="utf-8-sig")
    write_json(args.evidence_dir / "split.json", {
        "seed": SEED, "calibration_ids": calibration.sample_id.tolist(),
        "validation_ids": validation.sample_id.tolist(),
    })
    write_json(args.evidence_dir / "model.json", {
        "method": "last_close_with_ATR9_calibrated_interval",
        "target_coverage": TARGET_COVERAGE, "multiplier": final_q,
        "calibration_rows": len(train), "quantile_rank": final_rank,
        "price_floor": PRICE_FLOOR, "decimals": 6,
    })
    report = {
        "method": "last_close_with_ATR9_calibrated_interval",
        "seed": SEED, "target_coverage": TARGET_COVERAGE,
        "validation_calibration_rows": len(calibration),
        "validation_rows": len(validation),
        "validation_multiplier": validation_q,
        "validation_quantile_rank": validation_rank,
        "validation_metrics": metrics, "LAST_holdout_metrics": baseline,
        "reference_constants_from_slide_2": REFERENCE,
        "final_calibration_rows": len(train), "final_multiplier": final_q,
        "submission_rows": len(saved), "submission_sha256": sha256(output),
        "input_sha256": {name: sha256(args.data_dir / name) for name in
                         ("train.csv", "test.csv", "sample_submission.csv", "metadata.json")},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__},
        "external_model_calls": 0, "website_submissions": 0,
        "limitations": [
            "Holdout metrics describe the 309-row calibrated model, not the final 442-row calibration.",
            "Hidden test labels and website scores are unavailable.",
            "Coverage calibration assumes comparable calibration and test distributions.",
            "The website implementation and its exact epsilon were not accessible; local width epsilon is 1e-12.",
        ],
    }
    write_json(args.evidence_dir / "metrics.json", report)
    print(json.dumps({"validation": metrics, "LAST_validation": baseline,
                      "final_multiplier": final_q, "submission_rows": len(saved)},
                     ensure_ascii=False, indent=2))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
