# 长尾疑云

将课程原包 student_package.zip 放在本目录。以下命令均从本目录执行。完整训练使用 CPU，需要较长时间。

## 三折开发验证

```bash
python src/improve.py cv --mode compact
python src/regularized_cnn.py cv
python src/feature_classifier.py cv
python src/second_submission.py validate
```

分折种子为 20261117。第一条命令比较三层卷积基线和紧凑版。若工作目录中已有基线指标，脚本会复用该结果。后两种分类器为六层卷积网络和使用梯度方向直方图、颜色特征的支持向量机。验证阶段将三个分类器的折外概率等权平均，再按每折训练部分的类别占比修正。

## 全量训练与推理

```bash
python src/improve.py final --mode compact
mkdir -p artifacts_improved
cp work/improvement/full_compact/model.pt artifacts_improved/model.pt
python src/regularized_cnn.py full
python src/feature_classifier.py full --C 10 --weight balanced
python src/second_submission.py assemble
python src/second_submission.py predict --submission submission.csv
python src/train.py check --submission submission.csv
```

紧凑版训练输出在 work/improvement/full_compact 下，组装程序从 artifacts_improved 读取同一模型。复制步骤用于对齐这两个路径。各模型权重、验证记录和最终提交文件均在本地生成。只加载自己在本地训练产生的可信权重。
