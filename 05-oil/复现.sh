#!/bin/bash
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
archive="${1:-$src/学生包.zip}"
test -f "$archive" || { echo '请将学生包.zip 的完整路径作为第一个参数传入'; exit 1; }
out="$(mktemp -d "$src/油温复现.XXXXXX")"
echo "本次复现目录为 $out"
mkdir -p "$out"/{复现代码,提交区,图表,验证结果}
cp "$src/model.py" "$src/plots.py" "$out/复现代码/"
unzip "$archive" train_x.npy train_y.npy test_x.npy sample_submission.csv -d "$out/data"
cd "$out"
python3 -u 复现代码/model.py validate data
python3 -u 复现代码/model.py gated data
python3 -u 复现代码/model.py final data
python3 -u 复现代码/plots.py data
echo "复现结果保存在 $out"
