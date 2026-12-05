# ASR 词级时间对照

用同一批 16 kHz、单声道、16 位 PCM WAV 对照两套本地英语 ASR。第一轮用同一个人的两条录音，验证模型能否区分正常朗读和漏读 aloud，并能否生成可核听的 read after 片段。

## 1. 先录两条

在 Windows「录音机」或现有录音软件中录制。使用同一支麦克风和接近的语速，开头留一点安静时间。保存前完整听一遍，确认首尾完整，R02 只少一个词。

| 编号 | 实际朗读内容 |
| --- | --- |
| R01 | I usually read aloud after class. It helps me notice the words I miss. |
| R02 | I usually read after class. It helps me notice the words I miss. |

把文件放进仓库的 local/audio/asr/input/，保留真实扩展名，例如 R01.m4a 和 R02.m4a。WAV 也可以。每个编号保留一份输入。录音和人工标注放在 Git 忽略的 local/ 下。

~~~powershell
Set-Location 'D:\Homework\SpeakAI'
python .\experiments\asr\benchmark.py --check-inputs
~~~

看到 R01、R02 和各自的字节数，说明文件名和位置正确。出现 found 0 或高于 1 的数量时，核对文件夹、扩展名和同号副本。通过试听确认实际内容。

## 2. 准备共用环境与本机模型

沿用 TTS 阶段的 SpeakAI Conda 环境和项目 local/ 资产目录。在 PyCharm 的 PowerShell 终端从仓库根目录操作。

~~~powershell
$asrAssets = 'D:\Homework\SpeakAI\local'
$env:PIP_CACHE_DIR = Join-Path $asrAssets 'cache\pip'
$env:HF_HOME = Join-Path $asrAssets 'cache\hf-asr'
conda activate SpeakAI
python -m pip install -r .\experiments\asr\requirements.txt -c .\experiments\tts\requirements.txt
python -m pip check
python -c "import faster_whisper, kokoro_onnx, piper; print(faster_whisper.__version__)"
~~~

预期 pip check 显示 No broken requirements found，ASR 版本显示 1.2.1。脚本用 PyAV 19.0.2 将录音解码为一份 PCM WAV。faster-whisper 读取其中的样本数组，whisper.cpp 读取同一 WAV 文件。[faster-whisper 1.2.1](https://pypi.org/project/faster-whisper/1.2.1/) · [PyAV 19](https://github.com/PyAV-Org/PyAV/releases/tag/v19.0.0)

| 输入 | 固定来源与许可 |
| --- | --- |
| CTranslate2 base.en | [Systran 权重](https://huggingface.co/Systran/faster-whisper-base.en/tree/3d3d5dee26484f91867d81cb899cfcf72b96be6c)，MIT |
| GGML base.en | [ggml-base.en.bin](https://huggingface.co/ggerganov/whisper.cpp/blob/main/ggml-base.en.bin)，MIT，按下列 SHA-256 固定文件 |
| whisper-cli.exe | [whisper.cpp b5907](https://github.com/ggml-org/whisper.cpp/releases/tag/b5907)，取 Windows CPU x64 包，项目采用 [MIT 许可](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/LICENSE) |

~~~powershell
$modelDir = Join-Path $asrAssets 'models\asr'
$fastDir = Join-Path $modelDir 'faster-whisper-base.en'
$cppDir = Join-Path $asrAssets 'tools\asr\b5907'
$archive = Join-Path $asrAssets 'cache\whisper-b5907-x64.zip'
New-Item -ItemType Directory -Force -Path $fastDir,$cppDir,(Split-Path -Parent $archive) | Out-Null
hf download Systran/faster-whisper-base.en config.json model.bin tokenizer.json vocabulary.txt --revision 3d3d5dee26484f91867d81cb899cfcf72b96be6c --local-dir $fastDir
$ggml = Join-Path $modelDir 'ggml-base.en.bin'
Invoke-WebRequest 'https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin' -OutFile $ggml
Invoke-WebRequest 'https://github.com/ggml-org/whisper.cpp/releases/download/b5907/whisper-bin-x64.zip' -OutFile $archive

$files = @{
    (Join-Path $fastDir 'model.bin') = '2a166925539a16005f14ff328359f9b9adb9dc4fb631bb3b227526862e93e2ef'
    $ggml = 'a03779c86df3323075f5e796cb2ce5029f00ec8869eee3fdfb897afe36c6d002'
    $archive = 'ecca07b277d943e9b9f4712856a144b857271a6b333104e511e1988e80db582b'
}
foreach ($file in $files.Keys) {
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $files[$file]) {
        throw "SHA-256 mismatch: $file"
    }
}
Expand-Archive -LiteralPath $archive -DestinationPath $cppDir -Force
$asrCli = (Get-ChildItem -LiteralPath $cppDir -File -Recurse -Filter whisper-cli.exe).FullName
& $asrCli --version
~~~

成功时最后一行打印 CLI 版本。解压后的 DLL 与 EXE 保持原有相对位置。两套权重格式不同，均选 Whisper base.en。上述三个 SHA-256 来自原发布页。[CTranslate2 权重](https://huggingface.co/Systran/faster-whisper-base.en/blob/main/model.bin) · [GGML 权重](https://huggingface.co/ggerganov/whisper.cpp/blob/main/ggml-base.en.bin) · [Windows x64 ZIP](https://github.com/ggml-org/whisper.cpp/releases/expanded_assets/b5907)

## 3. 运行与核听

如果当前只准备好了 faster-whisper 权重，可先在已激活 SpeakAI 的 PyCharm Terminal 中记录基线并运行单引擎实验。`--engine faster-whisper` 只加载已有的本机模型。

~~~powershell
git rev-parse HEAD
python -B .\experiments\asr\benchmark.py --engine faster-whisper
~~~

两套引擎都准备好后，沿用同一批输入运行对照。

~~~powershell
git rev-parse HEAD
python .\experiments\asr\benchmark.py --assets-dir $asrAssets --cpp-executable $asrCli
~~~

脚本使用本地文件，固定英语、CPU 四线程和搜索宽度 5。两套引擎先直接识别录音，之后再用原文对齐。faster-whisper 用 float32 与词级时间。whisper.cpp 使用实验性的 -ml 1 -sow 模式，分段有多个词时，这些词参与转写比较，词时间留空。faster-whisper 单独计时加载，whisper.cpp 当前记录含加载的单次 CLI 用时。[faster-whisper 词级时间](https://github.com/SYSTRAN/faster-whisper/tree/v1.2.1#word-level-timestamps) · [whisper.cpp 词级时间](https://github.com/ggml-org/whisper.cpp/tree/v1.9.6#word-level-timestamp-experimental)

看到 Saved: …\metrics.json 表示该次运行生成了完整输出。运行目录在 local/audio/asr/runs/。按引擎核对：

1. R01 的 aloud 应为 matched，作为误报对照。
2. R02 的 aloud 应为 deleted。若 read 和 after 均有有效时间，目录会出现对应引擎的 R02-…-context.wav。回放从 read 的估计起点开始，在 after 的估计终点后留 0.30 秒，最晚到录音结束。`words` 中仍记录模型给出的词界。用播放器确认 read 和 after 都完整，留意带入的后续词。遇到词尾截断时试听 `…-extended-context.wav`。扩展回放在下一句估计起点前 0.10 秒结束，下一句缺少有效词界时用 `class` 的估计词尾加 0.30 秒。两种时间都以录音时长为上限。扩展片段可能带入 `class`，便于复核整个词。
3. 检查 WER、对应的增删替换次数以及有效词时间数量。WER 以录音实际朗读的预期词序为基准，因此 R02 有意少读的 aloud 本身不计入 WER。疑似漏读另与完整文章对齐。发音评测留待独立的声学验证。

有手工核对的词界后，用 --labels 路径传入 UTF-8 CSV。列名为 sample_id,word_index,start_seconds,end_seconds。word_index 按实际朗读词序从 1 开始，例如 R02 的 read 为 3、after 为 4。报告已标注词的匹配时间覆盖率，以及匹配词的开始和结束边界平均绝对误差（秒）。先独立标记时间，再对照模型输出。重新运行会创建新目录并保留上一轮。

在 local/evidence/ 保留含命令与结果的终端截图，按 E003 归档。先完成这两条真人录音的复听，再扩展替换、重复、增读、噪声与独立合成对照。

## 4. 真人替换样例 R03

用与 R01、R02 相同的麦克风，以相近语速读下面两句。第二句只把原文的 `notice` 换成 `count`。

> I usually read aloud after class. It helps me **count** the words I miss.

试听确认 `count` 清楚、两句话完整。把该次录音保存在 `local/audio/asr/input/`，命名为 `R03.m4a` 或 `R03.wav`，保留文件的实际扩展名。

~~~powershell
python -B .\experiments\asr\benchmark.py --sample R03 --check-inputs
python -B .\experiments\asr\benchmark.py --sample R03 --cpp-executable .\local\tools\asr\b5907\Release\whisper-cli.exe
~~~

检查命令应显示一条 `R03` 及其文件大小。出现 `found 0` 时核对名称和位置，出现多条时核对同号文件。识别结束后，在 `metrics.json` 中查看两个引擎的转写和 `article_differences`。本样例预期原文第 10 词 `notice` 被标记为 `substituted`，识别词为 `count`。WER 仍按实际朗读的句子计算，读出的 `count` 被正确识别时，该处 WER 不增加。合成检查和真人实验使用各自的输入、输出目录。

## 5. 真人重复样例 R04

沿用同一录音方式，第二句连着完整读两次 `notice`。其余词照原文读。

> I usually read aloud after class. It helps me **notice notice** the words I miss.

回听确认两次 `notice` 都完整，再将录音存入 `local/audio/asr/input/`，按实际格式命名为 `R04.m4a` 或 `R04.wav`。

~~~powershell
python -B .\experiments\asr\benchmark.py --sample R04 --check-inputs
python -B .\experiments\asr\benchmark.py --sample R04 --cpp-executable .\local\tools\asr\b5907\Release\whisper-cli.exe
~~~

在报告的 `repetitions` 中核对 `notice` 和对应区间，再根据词时间回听两次发声。脚本要求相邻同词在原文对齐中只有一个匹配位置，且两次发声均有有效、互不重叠的时间区间。`article_differences` 仍保留原始编辑距离对齐。若转写只保留一个 `notice`，本条重复检测计为漏检。

## 6. 真人增读样例 R05

用同一录音方式读下面两句。在第二句的 `me` 和 `notice` 之间加一个 `quickly`，其余照原文读。

> I usually read aloud after class. It helps me **quickly** notice the words I miss.

回听确认 `quickly` 清楚、两句完整。将录音存入 `local/audio/asr/input/`，按实际格式命名为 `R05.m4a` 或 `R05.wav`。

~~~powershell
python -B .\experiments\asr\benchmark.py --sample R05 --check-inputs
python -B .\experiments\asr\benchmark.py --sample R05 --cpp-executable .\local\tools\asr\b5907\Release\whisper-cli.exe
~~~

检查命令应显示 `R05` 及文件大小。识别完成后检查转写中 `me`、`quickly`、`notice` 的顺序，预期 `article_differences` 含 `quickly` 对应的 `inserted` 记录。若对齐偏移，回听目标区域并保留实际转写与对齐差异。

## 7. 真人背景噪声样例 R06

保持和 R02 相近的麦克风距离与语速，让稳定的风扇或空调声成为背景。按 R02 的读法，在第一句故意略去 `aloud`。

> I usually read after class. It helps me notice the words I miss.

回听确认两句话和背景声都能听到。按实际格式将录音保存为 `local/audio/asr/input/R06.m4a` 或 `R06.wav`。

~~~powershell
python -B .\experiments\asr\benchmark.py --sample R06 --check-inputs
python -B .\experiments\asr\benchmark.py --sample R06 --cpp-executable .\local\tools\asr\b5907\Release\whisper-cli.exe
~~~

与 R02 对照词错误率、`aloud` 的对齐状态，以及 `read after` 的回放是否可用。实际环境录音放在真人输入目录。对 R02 数字叠加噪声的对照使用 `local/audio/asr/noise-control/`，以保持同一段语音并控制信噪比。
