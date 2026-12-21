# 股市浮沉

将课程数据解压到 materials/student_release，确认该目录直接包含 train.csv、test.csv、sample_submission.csv 和 metadata.json。

```bash
python predict.py
```

以第 9 日收盘价为区间中心，用 9 日平均真实波幅确定半宽。以随机种子 42 固定划分 309 条校准样本和 133 条留出样本，比较校准区间与直接沿用第 9 日高低价的基线。最终用全部 442 条带标签样本重新校准。

预测写入 submission/sample_submission.csv，划分、留出预测和指标保存在 validation 目录。95% 是校准目标，实际覆盖率依赖样本分布。
