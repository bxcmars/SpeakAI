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

通过的维度写入 `local/data/pronunciation/score-calibration.json`，评分结果带稳定校准标识及留出集指标。已存在文件时脚本保留原文件。应用核对分析配置及模型签名，包括 VAD 方法和最短停顿阈值，只在训练和留出覆盖范围内应用各维度的映射。直接将 `phone-evidence-cases.json` 用作评分清单已实测返回退出码 1，提示需要带版本的人工评分清单。换模型、词典、转写或调整取证配置后需重新验证。实际误差、群体差异和误报率须由新的留出数据实测填写。
