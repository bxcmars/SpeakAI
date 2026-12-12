# Pronunciada 音素误读检测诊断

2026-12-12 · Windows 本机 SpeakAI Conda · PR #24 基线 `3ef2cec97d1feb3139f9508d3b7d6b1d18a2ea14`

L2-ARCTIC 原试验的 1.35% 召回（1/74）主要发生在已有分值的音素上。74 个可评人工错误中，58 个的原生接受概率至少为 0.90，26 个至少为 0.99。把两种候选阈值分别在开发说话者上定好后，连续分数的阈值在同一留出组把召回从 2.22% 提升到 31.11%，对应 14 条真实错误、8 条误报、31 条漏报。继续用原生分数做影子诊断。给学习者提供针对具体音素的纠正前，还需要在独立读稿与说话者上验证误报并核听对应音频。[公开验证原报告](pronunciada-public-validation.md#l2-arctic-人工音素标注小样本实测)

## 人工标签、映射与时间

`s` 是人工标注的音素替换，`d` 是删除。以标签的第一段为规范目标，按 TextGrid 时间中点归属人工词，再按词序和规范音素序取唯一配对。七处 `a` 为增读，单列。复核了 18 件 TextGrid 和原文的哈希，使用原版英语文本前端重建配对，与既有逐音素回执逐行一致。音素 `ipa` 表示模型文本端的目标音素。替换标签所记的实际读音在人工标注中，模型的 `ipa` 字段无法说明说话者发成哪个音。[L2-ARCTIC 人工标注格式](https://psi.engr.tamu.edu/l2-arctic-corpus-docs/#manual-annotation) · [Pronunciada 1.3.0 `PhoneResult`](https://github.com/moglearn/pronunciada/blob/v1.3.0/pronunciada/types.py)

| 人工目标 | 参考数 | 规范配对 | 未配对 | 有效原生概率和分数 |
| --- | ---: | ---: | ---: | ---: |
| 正确 | 432 | 412 | 20 | 397 |
| 替换 | 67 | 66 | 1 | 66 |
| 删除 | 10 | 8 | 2 | 8 |
| 合计 | 509 | 486 | 23 | 471 |

未配对的 23 处中，21 处的规范音素未出现在对应的模型词级目标序列，两处为无法唯一配对的 `/ɹ/`。IPA 归一化保留了 33 对深色 `/l/` 或卷舌元音。另有一条录音触发原生质量弃权，影响 15 个已经配对的人工正确位置。原阈值按所有带目标位置的人工错误计入三处未配对时，召回为 1/77（1.30%）。旧阈值的 73 个可评漏报仍然存在。[归一化和唯一配对](pronunciada_eval.py)

397 处人工正确和 66 处替换的模型时间窗中位长均为 20 ms。对应人工窗的交并比中位数为 .250 和 .248，起点平均绝对误差分别为 43.5 和 42.6 ms，终点分别为 35.9 和 35.5 ms。12 处正确和 5 处替换的模型窗与人工窗完全不重叠。八处有预测的人工删除也给出了正宽度的模型时间窗，删除位置不参与起止误差。模型窗来自规范目标对齐帧，需要结合上下文核听。[Pronunciada 1.3.0 结果组装](https://github.com/moglearn/pronunciada/blob/v1.3.0/pronunciada/scorer.py)

## 阈值冻结与实测

Pronunciada 的 `prob` 是在指定严格度下的原生接受概率，实验沿用 `strictness=0.5`。`score` 是原生连续音素分数，按专家 0–2 评分的范围缩放至 0–1。它们是两个输出字段。L2-ARCTIC 有效位置的人工错误率为 15.71%，连续分数的 AP 为 .464、ROC AUC 为 .720，接受概率的 AP 为 .377、ROC AUC 为 .674。两组分值重叠明显。连续分数在 L2 错误位置的中位数为 .950，而 SpeechOcean762 官方测试的错误位置中位数为 .493。SpeechOcean762 官方测试的人工错误率为 3.89%。L2 标签包括人工记录的替换与删除，SpeechOcean762 的阳性要求至少三位有效标注者中严格过半标 0 分。两套标签、语料和上游参与历史都不同，仅凭这组比较无法归因于单一差异。[上游分数与概率说明](https://github.com/moglearn/pronunciada/blob/v1.3.0/pronunciada/calibrate.py) · [PR #22 评测口径](pronunciada-evaluation.md) · [语料重叠记录](pronunciada-public-validation.md#上游数据使用)

先按固定盐 `SpeakAI-PR24-phone-diagnosis-v1` 对六个说话者 ID 作 SHA-256 排序，前三位开发、后三位留出，各九条录音。开发组 228 个有效位置中有 29 个错误，留出组 243 个有效位置中有 45 个错误。对每种字段，冻结开发组最大 F1 对应的阈值，同 F1 时依次优先较高精确率和较低阈值。SpeechOcean762 迁移规则的分数阈值独立使用 PR #22 官方训练组的 44,104 个有效位置，其中 2,332 个错误。先写策略文件，再使用 L2 留出和 SpeechOcean762 官方测试组。表中阈值四舍五入，策略文件保留实际精度。

| 测试范围和判定 | TP / FP / FN / TN | 精确率 | 召回率 | F1 |
| --- | ---: | ---: | ---: | ---: |
| L2 全部 18 条原基线，`prob < .5` | 1 / 1 / 73 / 396 | 50.00% | 1.35% | .026 |
| L2 留出 9 条同组基线，`prob < .5` | 1 / 0 / 44 / 198 | 100.00% | 2.22% | .043 |
| L2 留出，L2 开发 `prob <= .949515` | 13 / 11 / 32 / 187 | 54.17% | 28.89% | .377 |
| L2 留出，L2 开发 `score <= .888321` | 14 / 8 / 31 / 190 | 63.64% | 31.11% | .418 |
| L2 留出，SpeechOcean762 训练 `score <= .549219` | 1 / 0 / 44 / 198 | 100.00% | 2.22% | .043 |
| SpeechOcean762 官方测试，`prob < .5` | 948 / 923 / 777 / 41,700 | 50.67% | 54.96% | .527 |
| SpeechOcean762 官方测试，官方训练 `score <= .549219` | 984 / 573 / 741 / 42,050 | 63.20% | 57.04% | .600 |

100% 精确率对应一条提示。把两处未配对错误也计入分母，L2 分数阈值的留出召回是 14/47（29.79%）。留出组仅三人，且与开发组读同三条短句。上游已经使用 L2-ARCTIC 做过音素对照，SpeechOcean762 又参与上游模型拟合或选型。这里测到的是固定版本在这些样本上的阈值行为，正式启用仍需独立样本、原声核听和人工审查。[公开验证的上游语料记录](pronunciada-public-validation.md#上游数据使用)

## 本机复现

在已激活的 SpeakAI Conda 环境和仓库根目录执行。实测环境为 Windows 11 22631、Python 3.12.16、Pronunciada 1.3.0、praatio 6.2.2、NumPy 2.5.5 和 scikit-learn 1.9.1。输入为现有本机安装目录、L2 TextGrid 与 `predictions.jsonl`、PR #22 的 `train-fp16.jsonl` 与 `final-fp16.jsonl`。本轮复用了 CPU FP16 缓存回执，未重跑模型推理或下载文件。

```powershell
$env:PYTHONPATH = (Resolve-Path local/models/pronunciada/site).Path
$phoneReport = 'local/reports/pronunciada/phone-diagnosis-v1'
python -B -m experiments.pronunciation.pronunciada_phone_diagnosis freeze "$phoneReport/policy.json"
python -B -m experiments.pronunciation.pronunciada_phone_diagnosis evaluate "$phoneReport/policy.json" "$phoneReport/results.json"
python -B -m unittest tests.test_pronunciada_phone_diagnosis tests.test_pronunciada_l2arctic tests.test_pronunciada_eval
```

第一条 Python 命令冻结开发结果、输入摘要和阈值。第二条核对缓存、官方分组和文本映射后输出测试结果。两条命令成功时打印输出路径，已有同名文件会停止。重新运行时可选择新的本机报告目录。若读不到 Pronunciada 或回执，先查 `PYTHONPATH` 与 PR #22 回执侧车是否齐全。11 项相关 Python 测试和 `git diff --check` 已通过，README 的 `git check-ignore` 示例及两份报告均由 `local/` 规则覆盖。独立原声核听和第二台 Windows 电脑复现待验收。
