# 针刺深度估计

根据图像中的针体位置估计刺入长度 XD，输出单位为毫米（mm）。

## 环境

Python 3.10，使用 CPU。依赖版本见 `requirements.txt`。以下命令中的 `python` 应指向 Python 3.10。

```bash
python -m pip install -r requirements.txt
```

## 数据

使用原始数据包 `needle_student_package.zip`。将其放在本目录，执行：

```bash
python -m zipfile -e needle_student_package.zip .
```

解压后目录应为：

```text
student_package/
  train/
    images/
    train.txt
  test/
    images/
  sample_submission.txt
```

## 运行

在本目录执行：

```bash
python solve.py
```

程序读取 57 张训练图像和 200 张测试图像，完成针体定位、尺度标定和深度预测，输出 `submission.txt`。每行格式为 `图片文件名 深度值`，数值保留六位小数。

指定其他数据目录和输出位置：

```bash
python solve.py --data /path/to/student_package --output /path/to/submission.txt --artifacts /path/to/results
```

输入图像分辨率为 1920 × 1080。定位区域针对该组固定机位图像设置。

## 文件

- `solve.py`：数据读取、标定、验证和预测文件生成。
- `needle.py`：针体参考位置、针尾和皮肤接触点的定位。
- `requirements.txt`：依赖版本。
- `submission.txt`：200 张测试图像的预测结果。

运行后，`results/measurements.json` 保存图像测量结果，`results/validation.json` 保存训练数据的分组验证结果，`results/run.json` 保存标定参数与运行信息。

标定仅使用训练标签。分组验证在训练片段与验证片段之间留出相邻帧间隔，另进行不同运动片段的验证。测试集未提供真实标签，分组验证误差不代表测试集误差。
