# 百炼成钢

原程序由第三方编写，本目录保留原始代码，用于课程复现和方法比较。

将课程包的五个数据文件和模板放在本目录。文件名应与程序中的定义一致。

```text
samples_train.csv
samples_test.csv
process_hourly.csv
event_records.csv
history.csv
result_template_提交模板.csv
```

```bash
python open_challenge_solution.py
```

程序按预测时间筛选历史记录，分别比较指数加权均值、分产线滚动中位数和模型混合方案。随机种子为 42。10 月验证使用 9 月底冻结的历史实绩。补充验证使用 8 月底冻结的历史实绩，验证范围为 9 至 10 月。

程序写出 result.csv。已知本地复跑和随包结果的编号一致，但 329 行的两个预测值均不同，原因尚未确定。复现时请将随包结果另存，防止覆盖。
