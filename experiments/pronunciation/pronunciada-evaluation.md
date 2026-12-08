# SpeakAI 的 Pronunciada 专项验证

2026-12-08 · 实验基线 `2c4fdc7292d03b3e17988e2810345298d7f0b4b9` · [原评分 PR #21](https://github.com/bxcmars/SpeakAI/pull/21)

后续已按最少人工方案接入本机影子模式，另有公开标注音素检查、连续长文本与自动异常回归。这里保留 PR #22 的原始结论。 [影子评测记录](pronunciada-shadow-results.md)

Pronunciada 1.3.0 FP16 在同一批有旧预测的录音上降低了发音准确度和综合分的绝对误差。元音和辅音的绝对误差增加。官方全测试组的相关与覆盖有所改善。综合分在最差说话者上超过项目误差门槛，发音准确度和综合分还受到评审分歧限制。元音和辅音在该组达到已有数值门槛，独立启用验证仍未完成。当前有 **0 个可正式启用的维度**。建议进入影子评测与独立人评审查，见[接入提案](../../docs/superpowers/plans/2026-12-08-pronunciada-integration.md)。

## 数据来源和版本

- 使用已有的 SpeechOcean762 官方 `train` 和 `test`，各 2,500 条和 125 位说话者。保留五位专家原始标注。沿用原始音频和 [SpeakAI 转换入口](convert_speechocean762.py)。分组无说话者交叉，按音频内容检查无跨组重复。训练组均值用于朴素基线。 [OpenSLR SLR101 和数据许可](https://openslr.org/101/)
- Pronunciada 稳定版为 `1.3.0`，源代码提交 `cd237df985c0124c57d1bed5a3b414d66d7c5e36`。冻结的 ZIPA 主干约 64M 参数，将音频转为音素相关帧。Pronunciada 用词典和发音规则构造参考音素，在对齐后由回归头与专项模型生成分数与概率。上游资料的 ZIPA 训练语料清单未列出 SpeechOcean762，无法逐录音确认。Pronunciada 的英语评分头使用了官方训练组，上游迭代和模型大小选择看过官方测试结果。SpeakAI 对测试组作一次固定配置复现，并用另一批本机真人录音核对行为。 [模型结构](https://github.com/moglearn/pronunciada/tree/v1.3.0) · [ZIPA 论文](https://aclanthology.org/2025.acl-long.961.pdf) · [上游训练数据及许可证](https://github.com/moglearn/pronunciada/blob/v1.3.0/docs/LICENSING.md#2-shipped-data-files-and-what-they-were-fitted-on) · [上游模型选择记录](https://github.com/moglearn/pronunciada/blob/v1.3.0/results/small_model_2026-11-29.md#as-the-default-115)
- 上游公布的 Q4 基准使用其脚本与匹配策略。其脚本在部分未匹配位置填均值。本实验严格匹配规范词和音素，分开报告真实输出和缺失，避免将上游公开结果计为本机实测。 [上游基准代码](https://github.com/moglearn/pronunciada/blob/v1.3.0/bench/eval_english.py#L125-L230) · [上游基准表](https://github.com/moglearn/pronunciada/blob/v1.3.0/results/tables/learner_benchmark_tables.md#L58)
- 代码 Apache-2.0，ZIPA 与本次 Q4、FP16、FP32 权重 CC BY 4.0，模型附带英语 CMUdict 为 BSD-2-Clause。整个 wheel 还包含 CC BY-SA 4.0、MIT 等不同许可组件。SpeechOcean762 官方原包为 CC BY 4.0。 [发布版](https://github.com/moglearn/pronunciada/releases/tag/v1.3.0) · [wheel 及元数据](https://pypi.org/project/pronunciada/1.3.0/) · [组件许可](https://github.com/moglearn/pronunciada/blob/v1.3.0/docs/LICENSING.md)

## 安装、离线和精度选择

实测 Windows 11 23H2（22631.3880），Intel Core i9-14900HX，RTX 4060 Laptop（8,188 MiB，驱动 551.83），SpeakAI Conda Python 3.12.16。上游包要求 Python ≥3.10，当前 Python API 提供 CPU 推理。ONNX Runtime 1.32.0 枚举了 Azure 和 CPU 提供者，实验使用 CPU，CUDA 推理与显存占用无法在此版本测量。独立实验放到 `local/models/pronunciada/site`，只给实验进程设置 `PYTHONPATH`。原环境和实验环境的 `pip check` 均通过。Python 层的 socket/DNS 审计钩子在模型加载前启用。三种精度的实际推理都使用校验过的本机文件。 [上游 Windows CI](https://github.com/moglearn/pronunciada/blob/v1.3.0/.github/workflows/windows.yml) · [离线模型缓存](https://github.com/moglearn/pronunciada/blob/v1.3.0/docs/SERVER.md#the-model-file-offline-machines-and-containers)

| 权重 | 字节 | 训练组开发样本的准确度 MAE | 综合 MAE | 两项平均 | 开发样本 P50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Q4](https://huggingface.co/kimitonatsu/pronunciada/resolve/5859863ba5b627e5690c5ac707be723af2ea2f7f/zipa-small-crctc-500k/model.q4.onnx) | 52,322,306 | 4.546 | 4.755 | 4.650 | 376 ms |
| [FP16](https://huggingface.co/anyspeech/zipa-small-crctc-500k/resolve/dfe87c97662606fa6db90ad06f627d4363314744/model.fp16.onnx) | 131,607,660 | 4.462 | 4.676 | 4.569 | 287 ms |
| [FP32](https://huggingface.co/anyspeech/zipa-small-crctc-500k/resolve/dfe87c97662606fa6db90ad06f627d4363314744/model.onnx) | 260,267,872 | 4.460 | 4.684 | 4.572 | 284 ms |

固定训练组同样的 128 条有效录音，以准确度和综合分按说话者等权 MAE 的平均值选精度。FP16 排在首位，与 FP32 的差距约为 0.003 分，此次精度对比的计时也受到同时运行的旧引擎重算影响。选定 FP16 后才运行测试组。未重训、未在测试组拟合分数或选择阈值。官方测试组使用 4 个进程各 2 线程，2,500 条音频用时 201.5 秒。同批录音时长 P50 为 3.503 秒。单条调用 P50/P95 分别为 279/510 ms，进程 CPU 时间 P50/P95 为 1.031/1.781 秒，四个工作进程各自加载模型用时 7.08–7.73 秒，最高进程峰值内存约 597 MiB。训练组 2,500 条用时 205.0 秒。单进程两线程复跑长 5.10 秒的 R07 十二次，关闭结果缓存。加载 2.09 秒，推理中位 125 ms，峰值 513 MiB。

## 评分方法与官方测试结果

句级原生回归、词级 `score`、音素级 `score` 映射到 0–100。专家句级与词级 0–10 乘 10，音素 0–2 乘 50，`scores-detail.json` 的完整度本来就是 0–1。元音、辅音各按规范参考类别逐专家汇总，再取专家均值。模型侧按相同目标音素类别取均值，该类别的每个规范音素都需要唯一匹配和有效分。重音对照为标 10 的评审比例，标 10 也包括单音节词，因此重音行是概率代理指标。`prob` 用于另行分析误读二分类。检测规则冻结为音素 `prob < 0.5`，专家多数给 0（读错或漏掉）为正例。 [上游输出结构](https://github.com/moglearn/pronunciada/blob/v1.3.0/pronunciada/types.py#L105-L196) · [原数据评分量表](https://github.com/jimbozhang/speechocean762#the-scoring-metric)

| 测试维度 | 有效条数/2,500 | PCC | SRCC | MAE | RMSE | 较训练组均值的 MAE 改善 | 最差说话者 MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 发音准确度 | 2,497 · 99.88% | .825 | .800 | 6.12 | 8.53 | +45.8% | 15.47 |
| 综合分 | 2,497 · 99.88% | .844 | .825 | 6.09 | 8.16 | +44.6% | 19.10 |
| 元音表现 | 852 · 34.08% | .780 | .638 | 5.23 | 7.44 | +33.1% | 15.88 |
| 辅音表现 | 2,290 · 91.60% | .805 | .681 | 3.88 | 5.86 | +32.9% | 12.05 |
| 流利度 | 2,497 · 99.88% | .886 | .882 | 4.72 | 6.58 | +53.2% | 24.56 |
| 完整度 | 2,497 · 99.88% | .701 | .341 | 1.42 | 5.36 | −50.5% | 14.68 |
| 韵律 | 2,497 · 99.88% | .871 | .868 | 4.92 | 6.81 | +51.7% | 23.78 |

本表按说话者等权，每条录音的权重为该说话者有效录音条数的倒数。SRCC 对并列值取平均秩后用同权重。MAE、RMSE 与误差改善均在同一有效样本上计算。流利度与韵律在最差说话者上的误差分别为 24.56 和 23.78。完整度直接输出词出现比例，专家定义涉及朗读质量，且全集分布集中在高分。它的低 MAE 仍然输给训练组均值基线。训练组准确度与综合分的等权 MAE 为 3.98 和 4.40，训练组成绩用于核对分布和模型在参与开发样本上的差异。

| 测试粒度 | 有效参考位置/总参考位置 | PCC | SRCC | MAE | RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 单词 | 15,950 / 15,967 | .714 | .471 | 5.99 | 11.63 |
| 音素 | 44,348 / 47,369 | .704 | .499 | 6.88 | 12.95 |
| 词级重音概率 | 2,574 / 15,967 | .242 | .179 | 7.83 | 16.08 |

本表按词和音素位置统计，逐说话者结果也有回执。44,388 个规范音素配对中有 44,348 个具备可比较的人评与模型判定。TP 948、FP 923、FN 777、TN 41,700，对应 Precision .507、Recall .550、F1 .527。3 条录音因上游质量检查拒绝，涉及没有听到、音频太短或大多为静音。元音另有 1,645 条因某个目标音素缺少唯一规范配对而不计分，辅音另有 207 条。通过音频检查但未能唯一配对的元音位置以 `AH` 最多（1,775 处），其次为 `IH`（263）和 `AE`（230）。这反映两套规范音素序列的相容性，不能把缺少配对视为朗读者音素错误。2,213/2,500 条通过实验的全录音词界与音素界检查，回放上线还需要独立人工边界核验。

成人 1,220 条和儿童 1,280 条中，准确度有效样本为 1,220 与 1,277 条，MAE 为 6.52 与 5.74。元音有效样本为 346 与 506 条，MAE 为 4.91 与 5.54。综合分的 5–8 词组 MAE 为 6.28，0–4 和 9–12 词组分别为 5.36 与 5.70。质量估计 15–25 dB 的综合分 MAE 为 10.95（25 条），更高 SNR 组为 6.08（2,472 条）。发音准确度低于 50 分的组 MAE 明显增长，例如 25 至低于 50 分组为 17.64（162 条），75–100 分组为 4.13（1,633 条）。分组是描述统计，实验未控制设备、音质、熟练度和年龄之间的关联。

## 按同一录音比较两代方案

用原 Word-Anchor、HuBERT 和旧阈值复算旧分数，训练及测试各 2,500 条，校验数据签名、引擎签名、分组和各维度审计与 PR #21 完全吻合。既有正式分数只有通过阈值才发布，下表重算用的是原实验预测。分别以两套都有分且都有专家标签的录音交集重新计算，PCC 与 MAE 按说话者等权。

| 维度 | 共同有效条数 | PCC 旧 → 新 | MAE 旧 → 新 |
| --- | ---: | ---: | ---: |
| 发音准确度 | 635 | .304 → .715 | 6.08 → 4.55 |
| 综合分 | 631 | .515 → .762 | 5.55 → 4.65 |
| 元音表现 | 160 | .256 → .446 | 2.45 → 3.47 |
| 辅音表现 | 582 | .196 → .369 | 1.61 → 2.39 |

发音准确度和综合分的同录音 MAE 分别降低 25.2% 和 16.3%。元音、辅音的同录音 PCC 增加，但 MAE 分别升高约 41% 和 48%。官方全部有效录音与旧系统可出分子集的差异较大。比如辅音新模型全量 PCC 为 .805，在共同有效的 582 条变为 .369。最差说话者和低分组需要继续检查。

## 对照现有启用门槛

`pronunciada_gate` 复用项目现有的样本数量、人工分布和误差门槛。应用还要求目标是一句或一次明确的短句重读，并有充分声学证据。此处独立统计官方语句不超过 20 词、15 秒的规模核对。未用旧配对算法筛弃新模型的样本。门槛依据和迁移方式见[接入提案](../../docs/superpowers/plans/2026-12-08-pronunciada-integration.md)。

| 维度 | 短句范围训练/测试有效数 | 专家极差均值，训练/测试 | 按现有数据与数值门槛 |
| --- | ---: | ---: | --- |
| 发音准确度 | 2,491 / 2,497 | 23.98 / 26.14 | 两组评审极差超过 15 |
| 综合分 | 2,491 / 2,497 | 23.94 / 25.47 | 两组评审极差超过 15，最差说话者 MAE 19.10 超过 18 |
| 元音表现 | 871 / 852 | 11.89 / 12.35 | 官方同集数值门槛通过，范围内 MAE 5.23，距均值基线改善 30.3% |
| 辅音表现 | 2,259 / 2,290 | 8.94 / 8.90 | 官方同集数值门槛通过，范围内 MAE 3.88，距均值基线改善 31.9% |

元音和辅音仅达到同集复现门槛，且相同录音中的 MAE 均恶化。独立盲评、类别声学证据核验和雷达范围仍需审查。

## 真人录音与适用范围

- 本机真实录音 R01–R08 有独立既有样例设计。R01 的完整朗读得到完整度 100%。R02 中漏读的 `aloud` 被标为 `omitted`，词在场概率 .026。R03 `notice → count` 的目标词评分从控制录音的 .805 降为 .420，接口未给出实际词 `count`。R04 的重复和 R05 的增读仍返回完整度 100%，R04 的 `notice` 对齐区间还从预计的单词扩到 1.66 秒。R08 控制中的 `aloud` 被保留。内容错误继续用现有 ASR 提示。
- R07 的 `van` 原声人工候选窗为 3.68–3.87 秒，模型规范 `/v/` 时间窗 3.79–3.81 秒，开始与结束分别偏离 110 和 60 ms。普通 `/v/` 接受概率 .964，已指定 `/w/` 作对照时 `/v/` 的概率为 .0371。两种概率回答不同问题，示例也显示普通接受概率可漏掉定向混淆。定向对比需要明确写出预设的音素对。
- 官方训练组的已知标签案例中，`THEME`、`JEEP` 的目标 `/i/` 被提示错误，`SILK` 的 `/ɪ/` 漏报。`STUDENT` 的词尾 `/t/` 被提示错误，但该次音素区间是零宽。`FRANCE` 的词尾 `/s/` 被提示错误。专家音素 0 合并错读和缺失，无法从这些标签确认词尾删除或元音时长混淆。`OFFICER` 和 `JAYME'S` 均为五位专家标重音错误，模型的正确重音概率仍为 93.7% 与 91.2%。这些公开案例用于查找典型失败，来源与独立本机样例不同。
- 590 ms 的单词剪辑因噪音被拒绝。`I said fan.` 的 2.60 秒短句有原生输出。静音对照给出太短、大部分静音和听不到的原因。把同一个真人录音配到完全不同的句子时，完整度为 0%，仍返回发音准确度 35.49、综合分 36.03。应用的内容适用性和声学门槛需要控制这类情况。

| 长度输入 | 文本规模 | 录音 | 推理用时 | 结果 |
| --- | ---: | ---: | ---: | --- |
| 将同段原稿中句号改为逗号 | 14 词 | 10.3 秒 | 0.78 秒 | 可对齐，技术对照 |
| 实际本机文章朗读 | 14 词、2 句 | 42.54 秒 | 4.41 秒 | 有句级输出，词界和音素界通过结构检查 |
| 重复本机文章 | 28 词、4 句 | 85.58 秒 | 11.74 秒 | 进程峰值内存约 3.15 GiB |
| 重复两句真人录音 | 112 词、16 句 | 85.90 秒 | 16.04 秒 | 进程峰值内存约 3.19 GiB |

长文本探针表明技术上可以返回对齐，耗时和内存明显增长。现有真人样例只有一篇两句短稿通过本次完整测试，缺少带独立专家标注的自然长句和完整文章。重复拼接数据用于测试负载，不能确认真实全篇分数或跨句韵律。

## 复现与交付记录

安装前在 SpeakAI 环境中检查 `python -m pip check`。取得列出的文件后逐项比较 SHA-256。Wheel 写入 `local/models/pronunciada/downloads`，模型写入 `local/models/pronunciada/models/zipa-small-crctc-500k`。`pronunciada_eval` 会再次核对选定权重。

| 文件 | SHA-256 |
| --- | --- |
| `pronunciada-1.3.0-py3-none-any.whl` | `5207edb42a2546ea9fe7e3cc72041549a05bc2a0c2722e250a9dc4255d14e9d8` |
| `kaldi_native_fbank-1.23.3-cp312-cp312-win_amd64.whl` | `078b0b05925212ac43d1dc6a47af16f3a27c56bcd11f718a52d3943e4fbe174f` |
| `model.q4.onnx` | `17156f4e9342140d795fc24f65637a51109a0c5f4958771801f5fbfa4dc042d5` |
| `model.fp16.onnx` | `d45770f69fe348cb60ffd3a6ce797d041ffeed83b939c480e0585ed8e3e4474d` |
| `model.onnx` | `ec62e6f583cc3658c6a28a8841c65a6343e8c4b8b350ce1fd5bd8c717c280d96` |

在 PowerShell 搜集必需的两个 Windows x64 Python 3.12 wheel，固定发布版并校验，再安装到隔离目录。上游模型文件的下载链接见前面的精度表。用已下载的 [PyPI wheel](https://pypi.org/project/pronunciada/1.3.0/) 与 [Kaldi 前端 wheel](https://pypi.org/project/kaldi-native-fbank/1.23.3/) 执行以下步骤。用 Conda 激活的 Python 时可以加载 SoundFile，实验评分也支持直接读现有 16 kHz PCM16 WAV。

```powershell
$models = 'local/models/pronunciada'
$wheels = Join-Path $models 'downloads'
$assets = 'local/data/pronunciation'
$corpus = "$assets/speechocean762-release/speechocean762"
$out = 'local/reports/pronunciada'
$manifest = "$assets/speechocean762-scoring.json"
python -B -m pip install --no-index --no-deps --target "$models/site" "$wheels/kaldi_native_fbank-1.23.3-cp312-cp312-win_amd64.whl" "$wheels/pronunciada-1.3.0-py3-none-any.whl"
$env:PYTHONPATH = (Resolve-Path "$models/site").Path
python -B -m pip check

# 有原始语料但没有清单时，先用已有转换入口准备。
python -B -m experiments.pronunciation.convert_speechocean762 $corpus $manifest

# 精度选择仅复跑官方训练组开发样本。
foreach ($precision in 'q4', 'fp16', 'fp32') {
    python -B -m experiments.pronunciation.pronunciada_eval $manifest --split train --limit 128 --precision $precision --output "$out/dev128-$precision.jsonl"
}
python -B -m experiments.pronunciation.pronunciada_eval $manifest --split test --precision fp16 --workers 4 --output "$out/final-fp16.jsonl"
python -B -m experiments.pronunciation.pronunciada_eval $manifest --split train --precision fp16 --workers 4 --output "$out/train-fp16.jsonl"
python -B -m experiments.pronunciation.pronunciada_gate $manifest "$out/train-fp16.jsonl" "$out/final-fp16.jsonl" "$out/release-gate-fp16.json"

# 去掉测试输出中的训练标签副本，合并两组已推理回执。
Get-Content "$out/train-fp16.jsonl" | Set-Content "$out/official-fp16.all-scored.jsonl" -Encoding utf8
Get-Content "$out/final-fp16.jsonl" | Where-Object { $_.Contains('"split": "test"') } | Add-Content "$out/official-fp16.all-scored.jsonl" -Encoding utf8
python -B -m experiments.pronunciation.pronunciada_previous $manifest --predictions "$assets/pronunciada-previous.predictions.jsonl" --audit "$assets/pronunciada-previous.audit.json" --checkpoint 'local/cache/pronunciation/pronunciada-previous.features.sqlite' --historical-audit "$assets/speechocean762-final.audit.json" --workers 8
python -B -m experiments.pronunciation.pronunciada_metrics "$out/official-fp16.all-scored.jsonl" --previous "$assets/pronunciada-previous.predictions.jsonl" --spk2age "$corpus/train/spk2age" --spk2age "$corpus/test/spk2age" --output "$out/official-fp16.metrics.json"

# 有既有 R01–R08 和本机录音的工作区可复跑核听回执。
python -B -m experiments.pronunciation.pronunciada_cases --output "$out/extended-input/cases.json" --official-manifest $manifest
python -B -m experiments.pronunciation.pronunciada_eval "$out/extended-input/cases.json" --split independent --precision fp16 --details --output "$out/extended-fp16.jsonl"
```

权重或清单不符会停止，静音和无证据录音在逐条回执中有原因。评测输出有版本和参数侧车，四进程跑满会显示 `2500/2500`。重跑使用新的报告路径，续跑逐条推理可复用相同配置的 JSONL。Windows 托管沙箱可能阻止 `multiprocessing` 和本机录音目录的读取，必要时用同一个 Conda 环境在正常 PowerShell 终端运行。

实际完成的验收状态如下。

| 状态 | 实际验收 |
| --- | --- |
| 通过 | 三精度模型离线 CPU 推理、官方训练和测试各 2,500 条、旧引擎审计复算、真实原声行为核对、长文本技术探针、现有网页 Edge 端到端训练和正式短句回退、126 项 Python 与 19 项 Node 回归 |
| 暴露的问题 | 单词短剪辑被拒，原文错配仍有原生分，音素位置、重音和元辅音的限制见结果。静音弃权对照按预期通过。 |
| 未执行 | GPU 推理，因为固定公开版本只有 CPU；Pronunciada 的正式网页完整训练流程属于正式接入阶段 |
| 待独立验证 | 专家对本机真人录音盲评、自然长句与完整文章整体准确度、词和音素诊断教学精确率、第二台 Windows 电脑复现 |

实验本机日志归在 `local/reports/pronunciada`。`official-fp16.metrics.json` 包括逐说话者误差、长度、年龄、分数和音质分组。`release-gate-fp16.json` 保留门槛判断与弃权原因，`extended-fp16.jsonl` 保留案例时间和原生字段。`installation.png` 与 `offline-inference.png` 由实际安装及推理日志渲染，现有网页验收截图位于测试日志 `frontend-regression.log` 所记录的测试目录。项目历史基线、官方研究资料、AI 辅助的指标设计与模型对照结论分别可追溯至 PR #21、固定版本链接和本实验脚本。原始录音、模型权重、数据库和逐条回执都在被忽略的 `local/` 目录。
