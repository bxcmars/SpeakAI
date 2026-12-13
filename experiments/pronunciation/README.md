# 本机音素证据复核

在 Windows 的 `SpeakAI` Conda 环境运行。此次实验沿用 MFA 3.3.7、MFA 发布的英语 `english_us_arpa` v3.0.0 声学模型和词典（CC BY 4.0），以及在 ONNX Runtime CPU 中运行的 HuBERT INT8 音素模型（Apache-2.0）。HuBERT 来自 `ron-jo/hubert-base-phoneme-en-onnx` 导出 `f3bb2cd6e990ec859a9a2f7bb5e29d083893dd41`，对应 `Peacockery/hubert-base-phoneme-en` 的词表和配置 `132c3327b3150dc081f14035e1d31adb6db5074a`。模型、词典、真人音频和标注放在 `local/`。

## 运行

准备 16 kHz 单声道 PCM16 WAV 与 UTF-8 英文转录。将用例清单保存在 `local/data/pronunciation/phone-evidence-cases.json`。路径相对仓库根目录，词序号和句序号均从 1 开始。用例中的时间均以原录音的秒数表示。

```json
{
  "recordings": [
    {
      "id": "sample01",
      "wav": "local/audio/sample01.wav",
      "transcript": "local/data/pronunciation/sample01.lab",
      "targets": [
        {
          "word": "after",
          "word_index": 4,
          "phone": "F",
          "reference": [1.30, 1.36],
          "reference_basis": "listened_mfa_clip",
          "sentence_start": 0,
          "sentence_end": 3.0,
          "sentence_index": 1
        }
      ]
    }
  ]
}
```

`reference_basis` 区分人工选区 `manual_focus_interval`、人工试听过的模型区间 `listened_mfa_clip` 和此前的模型估计 `prior_mfa_estimate`。

```powershell
conda activate SpeakAI
python -B experiments/pronunciation/verify_phone_evidence.py local/data/pronunciation/phone-evidence-cases.json
```

脚本使用本机模型运行两种对齐器，为每个目标对照完整录音、所在整句、以及将指定参考区间置零的完整录音。前两种保留目标音频样本。置零只改动指定区间，转录和原音时间轴保持一致。MFA 用一个任务，HuBERT 用四个推理线程。若 `mfa` 找不到，确认当前环境的 `Scripts` 和 `Library/bin` 在 PATH 中。

## 查看证据

出现 `Saved:` 即可打开输出目录中的 `acceptance.json`。这里保存命令、模型 SHA-256、耗时、输入采样范围、对齐位置、与参考区间的重叠以及 HuBERT 候选帧上的最高类别。每个条件的 `input.wav` 是该次分析实际使用的输入。各引擎的候选区间另有以原录音切出的 WAV，方便用同一时间轴复听。

R02、R06 和 R07 来自此前的可行性实验。它们适合检验位置和类别的稳定性。独立误报率需使用单独留出的合格读法和偏差读法，并由人工标注核对。

本轮完整录音与整句输入的 HuBERT 候选位置和最高类别在四处目标上相同。MFA 在三处区间相同，R07 的 `van` 从 `3.54–3.57` 秒变为 `3.65–3.80` 秒，后者与人工选区 `3.68–3.87` 秒重叠。

R02 的 `after` 参考区间置零后，HuBERT 仍在原位置给出 `F` 作为最高类别。候选帧对应的输入样本全为零。R06 同类对照在同一位置变为空白，R07 的 `van` 则从 `W` 变为 `D`，并移到人工选区之前。这些对照用于判断证据的稳定性。发音误报率仍需独立数据。

## 正式报告中的音素候选

正式报告在 ASR 能唯一定位到原文词的区间提取证据。HuBERT 在实际录音上推理，每段最多八秒，保留相邻声音作为模型上下文。每 20 毫秒取一帧，只有完整落在原词窗内的帧才可进入该词的证据。分析版本 `hubert_ctc_word_window_v2` 提取去除控制标记的模型音素候选，再与美国英语词典读法对照。词典混合纯音素和带前置数值权重的行，两种行均保留完整的目标音素序列。窗口内峰值的模型后验至少为 0.55，原始 PCM 同帧 RMS 至少为 −55 dBFS，词典位置须在最优路径和读法之间唯一。以上阈值用于保留可回听的定位候选。词级时间依赖转写，词窗缺失或偏移时会减少覆盖。回放片段包含候选前后最多 240 毫秒的原始声音。

```powershell
conda activate SpeakAI
python -B -m experiments.pronunciation.verify_app_phone_candidates
```

该命令复用应用的转写、词窗、停顿和音素实现，打印基线、模型摘要、覆盖、耗时与逐采样回放检查。临时静音对照位于 `local/reports/`，比较后即删除。2026-12-07 在基线 `26ae3a2f33529876f858b030eeafa6bf4a1af28b` 上以 Windows、Python 3.12.16、NumPy 2.5.5 和 ONNX Runtime 1.32.0 CPU 运行，HuBERT 使用四个线程。模型权重 SHA-256 为 `87d0debefeef6ebbc2b5e5bcdafeeebf171714c424abe517c66cedac198eba06`，词典沿用上文的 MFA 英语词典。

| 样例 | 原文目标词 | 可靠词窗 | 有候选的词 | 回放逐采样核对 | 音素步骤耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| R02 | 14 | 11 | 4 | 7 | 0.980 秒，含首次加载 |
| R06 | 14 | 13 | 5 | 9 | 0.161 秒 |
| R07 | 6 | 0 | 0 | 无 | 调用后直接返回 |

R02 `notice` 的 `N` 候选所在的采样 `[96360, 97000)` 置零后，原位置未保留候选。该对照保持词窗固定，使结果能反映 PCM 变化。R02、R06 的 `after/F` 未达到正式报告候选条件。R07 的转写重复 `I said`，无法为 `fan` 和 `van` 提供可靠词窗。人工选区的 HuBERT 结果在上节记录。上表验证位置、PCM 回放及拒绝条件，仍需人工核听这些正式报告输出，并独立评估音素定位误差、误报和漏报。

## 启用数值评分的校准

现有的 R02、R06、R07 清单提供时间区间和复核记录，缺少独立评分和按说话者留出的验证集。当前报告保留覆盖与回放，`scores` 为 `null`。`insufficient_acoustic_coverage` 表示当前录音未达到数据覆盖要求。满足覆盖后，缺少校准文件会显示 `calibration_required`。

校准输入是放在 `local/data/pronunciation/` 的 JSON 清单。录音须为经同意使用的真人 16 kHz 单声道 PCM16 WAV。WAV 路径相对清单位置，`speaker` 使用稳定匿名编号，`split` 取 `train` 或 `holdout`。同一说话者的所有朗读和重读必须放在同一组。训练集和留出集都要覆盖拟部署的任务、口音、设备、语速以及合格和偏差读法。用定好的分组做一次最终留出评估。如果调整了阈值或模型，用另一组未参与调参的说话者验收。合成读音、ASR 结果和模型自动标签不进入人工校准。

清单顶层需要 `rubric_version` 等于 `reading_rubric_0_100_v1`，以及 `recordings` 数组。每条记录提供 `id`、`speaker`、`split`、`source`（固定为 `human`）、`wav`、`reference`（预设英文原文）和 `ratings`。`ratings` 每项包含不同的 `rater` 编号和所评维度的 0–100 分。至少两位评审独立听原声并对照预设原文，评分时对系统输出和另一位评审的评分保持盲态。将纵向数据放入同一清单前，固定如下维度口径及评审样例，使 0、50、100 分别对应大量偏差、部分达标、基本稳定达标。

| 独立评分键 | 评审依据 | 校准输入 |
| --- | --- | --- |
| `pronunciation_accuracy` | 目标词实际发音的清晰度和音段实现 | 参考音素与有声学候选的位置匹配情况 |
| `overall` | 原文实现、可懂度和语流合成印象 | 音素候选匹配、每秒有证据音素和长停顿占比 |
| `vowels` | 元音的实际实现 | 元音候选匹配 |
| `consonants` | 辅音的实际实现 | 辅音候选匹配 |

```powershell
conda activate SpeakAI
python -B -m experiments.pronunciation.calibrate_app_scores local/data/pronunciation/score-labels.json
```

脚本检查同一人的分组、重复 PCM 和评分范围，按应用路径提取实测特征。至少需要五个目标词、16 个目标音素、90% 的原文词有词窗和词典读法、75% 的原文词有候选、55% 的目标音素位置有唯一配对。某个音类维度还需要至少六个可计目标音素。综合评分还需有 Silero 实测的语音活动和停顿。每个维度独立拟合最小二乘映射，验证时说话者等权。训练组至少需要 8 人和 40 条有效录音，留出组至少 4 人和 20 条有效录音。两组的人工评分跨度各至少 25 分，平均评审极差各不高于 15 分。留出集要求相关系数至少 0.60，平均绝对误差至多 12 分，单个说话者的平均绝对误差至多 18 分，并至少比用训练组均分预测的基线降低 10%。这些是当前项目的启用阈值，仍需按目标使用人群复核。

通过的整篇朗读维度写入 `local/data/pronunciation/score-calibration.json`，评分结果带稳定校准标识及留出集指标。已存在文件时脚本保留原文件。应用核对分析配置及模型签名，包括 VAD 方法和最短停顿阈值，并检查本次特征是否处于经留出集验证的训练范围。直接将 `phone-evidence-cases.json` 用作评分清单已实测返回退出码 1，提示需要带版本的人工评分清单。换模型、词典、转写或调整取证配置后需重新验证。实际误差、群体差异和误报率须由新的留出数据实测填写。

### SpeechOcean762 短句评分

原始语料来自 OpenSLR SLR101。使用发布包的 `train` 和 `test` 列表及 `resource/scores-detail.json`，许可为 CC BY 4.0。[OpenSLR SLR101](https://openslr.org/101/) · [标注说明](https://github.com/jimbozhang/speechocean762#metadata)

```powershell
conda activate SpeakAI
$scores = 'local/data/pronunciation'
$corpus = "$scores/speechocean762-release/speechocean762"
python -B -m experiments.pronunciation.convert_speechocean762 $corpus "$scores/speechocean762-training.json" --train-only
python -B -m experiments.pronunciation.calibrate_app_scores "$scores/speechocean762-training.json" --pilot 64 --workers 4 --audit "$scores/speechocean762-pilot-64.json"
python -B -m experiments.pronunciation.convert_speechocean762 $corpus "$scores/speechocean762-scoring.json"
python -B -m experiments.pronunciation.calibrate_app_scores "$scores/speechocean762-scoring.json" --workers 8 --audit "$scores/speechocean762-final.audit.json"
```

转换命令保存逐专家原始标注和审计。句级准确度和综合分乘以 10。逐专家读取每个参考音素的 0、1、2 分，根据参考音素归入元音和辅音。插入音不计入参考音素平均分。校准使用两个音类的专家均分，各自乘以 50。正式转换还检查说话者隔离和跨组 PCM 重复。生成的数据保持在 `local/`。

训练试跑按说话者、句长和专家准确度抽样，汇总词时间、词典覆盖、音素证据及排除原因。正式命令使用官方训练组拟合参数和特征范围，并在官方测试组中核验该范围内的样本。即使没有维度通过，审计仍记录有效样本、相关系数、平均绝对误差和训练均分基线。可计算的误差提供数值，无法计算时为 `null`。通过的短句维度写入 `short-sentence-calibration.json`。每次重跑使用新的审计文件名。

在正式网页打开「朗读训练」的首读报告，从「重读范围」的「完整句」中选句，录音并提交，在「发音分析」点击「分析发音证据」。短句校准适用于原文完整句、最多 20 个词且录音最多 15 秒的重读。整篇首读单独选用整篇校准文件。达到证据门槛并处于校准范围的维度逐项显示，有三个及以上维度取得有效分数才显示雷达图。其余情况下仍可查看能取到的识别词速、停顿、原声和音素证据。

2026-12-08 在 Windows 和现有 SpeakAI Conda 环境验收。OpenSLR 压缩包解压后转换 5,000 条录音，官方训练与测试组各 2,500 条、125 位说话者。两组说话者和 PCM 采样摘要均无交叉。压缩包 SHA-256 为 `876c34b828c2ebcc35ba2ff1ba5947d50e6b0162fc4a4af91db0942422b3bdd5`。

训练组 64 条试跑中，原证据路径采纳 156/398 个词和 280/850 个可定位词的目标音素，0 条满足评分证据门槛。短句路径使用现有 HuBERT 的独立 CTC 音素候选，并在稳定词时间内及相邻词的 240 毫秒边界内做单调对齐。只有与目标匹配的真实候选能跨词时间边界，歧义配对留空。采用相同的证据门槛后，273/398 个词有候选，690/882 个可定位词的目标音素有配对，14/64 条达到评分所需的证据覆盖。整篇原声证据路径独立保留。短句训练样例的静音和不相关录音对照均未获得可校准特征，正样例的 22 个回放片段与保存 PCM 逐采样一致。

Edge 的 SpeechOcean762 真人样例验收沿用前端脚本，将训练清单路径作为第五个参数。仅验证该场景时，再加 `--only-official`。样例 `000010011` 展示了证据不足原因、识别词速、停顿及可回听的音素。样例 `013090179` 有可评分的声学特征，页面提示需有通过验证的校准。整篇报告使用单独的评分范围。最终浏览器与服务端日志在 `local/cache/app/frontend-1796693942580/`。

#### 官方测试组结果

完整校准使用 8 个本机进程。运行环境为 Python 3.12.16、faster-whisper 1.2.1、CTranslate2 4.9.1 和 ONNX Runtime 1.32.0 CPU。训练组 594/2,500 条和测试组 635/2,500 条产生至少一项可用评分特征。各维度按各自需要的特征和训练范围计算可用样本数。留出误差按说话者等权，分数范围为 0–100，基线使用该维度的训练组人工均分。

训练和测试组分别有 2,309 条及 2,307 条可回听候选。测试组 15,967 个目标词中，11,930 个有可靠词时间，11,926 个同时有词典读法，11,371 个有声学候选。局部条件下可定位的 34,570 个目标音素中，27,878 个有配对。测试组排除以缺少足够的词时间与词典共同覆盖（1,397 条）及目标音素数不足（1,297 条）为主，排除原因可以重叠。

| 维度 | 训练样本 | 可评分测试样本 | 相关系数 | MAE / 基线 MAE | 未通过的门槛 |
| --- | ---: | ---: | ---: | ---: | --- |
| 发音准确度 | 594 | 635 | 0.304 | 6.08 / 6.50 | 两组评审平均极差 23.92 / 25.07 分，最差说话者 MAE 19.92，基线改善 6.54%，相关系数低于 0.60 |
| 综合分 | 594 | 631 | 0.515 | 5.55 / 6.46 | 两组评审平均极差 23.50 / 24.43 分，相关系数低于 0.60 |
| 元音表现 | 564 | 604 | 0.247 | 2.66 / 2.68 | 相关系数低于 0.60，基线改善 0.90% |
| 辅音表现 | 589 | 634 | 0.205 | 1.63 / 1.65 | 训练人工分数跨度 18 分，相关系数低于 0.60，基线改善 1.50% |

本次 0 个维度通过，应用维持声学证据和可用的语速、停顿与原声反馈。完整聚合审计位于 `local/data/pronunciation/speechocean762-final.audit.json`，包含各组排除原因和每项门槛。分析管线标识为 `9907b3d08e9db39c91da1646aa35054838d9215bebde4f8e17550b54d47e6797`。测试组用于这次最终验证，未来改进需要另一批独立说话者做最终验证。
