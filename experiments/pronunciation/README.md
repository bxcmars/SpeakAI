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
