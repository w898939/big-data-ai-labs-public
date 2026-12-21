"""Run CPU localization, calibration, validation, and submission export."""
import argparse
import hashlib
import json
import platform
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import scipy

from needle import measure

ROOT = Path(__file__).resolve().parent
TOTAL_LENGTH_MM = 37.0
MAX_DEPTH_MM = 12.0


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calibration(z, labels):
    # The dark attachment is a reproducible reference on the rigid needle.
    # Its physical distance from A is estimated using training labels only.
    length = float(np.dot(z, TOTAL_LENGTH_MM-labels)/np.dot(z, z))
    if not 14 <= length <= 25:
        raise ValueError('Calibrated reference lies outside the handle segment')
    return length


def predict(z, reference_length):
    return np.clip(TOTAL_LENGTH_MM-reference_length*z, 0, MAX_DEPTH_MM)


def metric(labels, predicted):
    error = np.abs(labels-predicted)
    return {'n': len(labels), 'mae_mm': float(error.mean()),
            'rmse_mm': float(np.sqrt(np.mean(error**2))),
            'maximum_error_mm': float(error.max()),
            'fraction_within_0_5_mm': float(np.mean(error <= .5)),
            'fraction_within_1_mm': float(np.mean(error <= 1))}


def evaluate(z, labels, splits):
    predictions = np.full(len(labels), np.nan)
    median = predictions.copy()
    mean = predictions.copy()
    folds = []
    for training, validation in splits:
        reference = calibration(z[training], labels[training])
        predictions[validation] = predict(z[validation], reference)
        median[validation] = np.median(labels[training])
        mean[validation] = np.mean(labels[training])
        folds.append({'training_indices': training.tolist(),
                      'validation_indices': validation.tolist(),
                      'reference_length_mm': reference,
                      **metric(labels[validation], predictions[validation])})
    valid = np.isfinite(predictions)
    return {'geometric_model': metric(labels[valid], predictions[valid]),
            'constant_median_baseline': metric(labels[valid], median[valid]),
            'constant_mean_baseline': metric(labels[valid], mean[valid]),
            'folds': folds,
            'predictions': [float(v) if np.isfinite(v) else None for v in predictions]}


def verify_submission(path, expected_names):
    lines = path.read_text(encoding='utf-8').splitlines()
    if len(lines) != len(expected_names):
        raise ValueError('Wrong prediction count')
    names, values = [], []
    for line in lines:
        match = re.fullmatch(r'([0-9]+\.jpg) ([0-9]+\.[0-9]{6})', line)
        if not match:
            raise ValueError(f'Invalid submission line: {line!r}')
        names.append(match[1])
        values.append(float(match[2]))
    if names != expected_names or len(set(names)) != len(names):
        raise ValueError('Missing, duplicated, or misordered filenames')
    values = np.array(values)
    if not np.isfinite(values).all() or not ((values >= 0) & (values <= MAX_DEPTH_MM)).all():
        raise ValueError('Nonfinite or physically out-of-range predictions')
    return {'line_count': len(lines), 'unique_filenames': len(set(names)),
            'min_mm': float(values.min()), 'max_mm': float(values.max()),
            'sha256': file_hash(path)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=ROOT/'student_package')
    parser.add_argument('--output', type=Path, default=ROOT/'submission.txt')
    parser.add_argument('--artifacts', type=Path, default=ROOT/'results')
    args = parser.parse_args()
    start = time.monotonic()
    cv2.setNumThreads(2)
    args.artifacts.mkdir(parents=True, exist_ok=True)
    rows = [line.split() for line in (args.data/'train/train.txt').read_text().splitlines()]
    if len(rows) != 57 or any(len(row) != 2 for row in rows):
        raise ValueError('Expected 57 training labels')
    train_names = [row[0] for row in rows]
    if train_names != [f'{i}.jpg' for i in range(57)]:
        raise ValueError('Unexpected training sequence')
    labels = np.array([float(row[1]) for row in rows])
    if not np.isfinite(labels).all():
        raise ValueError('Nonfinite training labels')
    test_names = [line.split()[0] for line in (args.data/'sample_submission.txt').read_text().splitlines()]
    if test_names != [f'{i}.jpg' for i in range(300, 500)]:
        raise ValueError('Unexpected test sequence')
    train_paths = [args.data/'train/images'/name for name in train_names]
    test_paths = [args.data/'test/images'/name for name in test_names]
    for folder, names in [('train', train_names), ('test', test_names)]:
        if {p.name for p in (args.data/folder/'images').glob('*.jpg')} != set(names):
            raise ValueError(f'Image list mismatch for {folder}')
    first = cv2.imread(str(train_paths[0]))
    if first is None:
        raise ValueError('Cannot read the reference training image')
    template = first[386:419, 1225:1252].copy()
    measurements, image_hashes = [], {}
    for index, path in enumerate(train_paths+test_paths):
        result = measure(cv2.imread(str(path)), template)
        split = 'train' if index < len(labels) else 'test'
        result.update({'filename': path.name, 'split': split})
        measurements.append(result)
        image_hashes[f'{split}/{path.name}'] = file_hash(path)
        if (index+1) % 25 == 0 or index+1 == len(train_paths+test_paths):
            print(f'Processed {index+1}/{len(train_paths+test_paths)} images', flush=True)
    z = 1 + np.array([row['length_ratio'] for row in measurements])
    idx = np.arange(len(labels))
    blocks = np.array_split(idx, 5)
    purged = [(idx[(idx < block[0]-3) | (idx > block[-1]+3)], block) for block in blocks]
    motions = [(np.arange(0, 29), np.arange(32, 57)),
               (np.arange(32, 57), np.arange(0, 29))]
    validations = {
        'purged_5_fold': evaluate(z[:len(labels)], labels, purged),
        'opposite_motion': evaluate(z[:len(labels)], labels, motions),
        'limitations': [
            'Development validation on one 57-frame labeled recording, not an independent test score.',
            'Methods were compared using these development data; no untouched labeled test set exists.',
            'A fixed unlabeled appearance template is extracted from training image 0 for localization.',
            'Motion blur and uncertain skin contact can increase individual-frame errors.',
        ],
    }
    reference = calibration(z[:len(labels)], labels)
    values = predict(z[len(labels):], reference)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(''.join(f'{name} {value:.6f}\n' for name, value in zip(test_names, values)), encoding='utf-8')
    format_result = verify_submission(args.output, test_names)
    code_hashes = {name: file_hash(ROOT/name) for name in ['solve.py', 'needle.py']}
    metadata = {
        'model': 'rigid_needle_ratio_with_continuous_ridge_trace',
        'reference_length_mm': reference, 'total_length_mm': TOTAL_LENGTH_MM,
        'maximum_insertion_mm': MAX_DEPTH_MM,
        'geometry_assumption': 'AB=14 mm, BC=11 mm, CD=12 mm; weak perspective and rigid reference.',
        'temporal_smoothing': False,
        'training_predictions_mm': predict(z[:len(labels)], reference).tolist(),
        'test_predictions_mm': values.tolist(), 'training_labels_mm': labels.tolist(),
        'input_image_hashes': image_hashes,
        'label_sha256': file_hash(args.data/'train/train.txt'),
        'template_sha256': hashlib.sha256(template.tobytes()).hexdigest(),
        'code_sha256': code_hashes, 'submission_checks': format_result,
        'runtime': {'python': sys.version.split()[0], 'numpy': np.__version__,
                    'opencv': cv2.__version__, 'scipy': scipy.__version__,
                    'architecture': platform.machine(), 'opencv_threads': cv2.getNumThreads(),
                    'elapsed_seconds': time.monotonic()-start},
    }
    for name, obj in [('measurements.json', measurements), ('validation.json', validations), ('run.json', metadata)]:
        (args.artifacts/name).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'submission': str(args.output), 'checks': format_result,
                      'validation_mae_mm': validations['purged_5_fold']['geometric_model']['mae_mm'],
                      'elapsed_seconds': metadata['runtime']['elapsed_seconds']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
