# Windows 本地 TTS 对照实验

在独立 Conda 环境里使用 CPU，比较 Kokoro ONNX 0.6.1 和 Piper TTS 1.8.0。每套引擎各用一个美式和英式音色，两套接受相同文本与语速设置。Kokoro 使用 `af_heart` 和 `bf_emma`，Piper 使用 `en_US-ljspeech-medium` 和 `en_GB-alba-medium`。实验比较的是这些配置的实际表现，音色与口音差异会影响听感。[Kokoro ONNX](https://pypi.org/project/kokoro-onnx/0.6.1/) · [Piper TTS](https://pypi.org/project/piper-tts/1.8.0/) · [模型来源与许可](assets.json)

## 1. 创建实验环境

在 PyCharm 打开现有仓库。在项目根目录的 PowerShell 终端逐行运行。命名环境 `SpeakAI` 建在 Miniconda 的 `envs` 目录，包缓存放在项目的 `local/` 内。目录变量只作用于当前终端会话。

```powershell
$env:CONDA_ENVS_PATH = Join-Path (conda info --base) 'envs'
$env:CONDA_PKGS_DIRS = Join-Path $PWD.Path 'local\cache\conda'
conda create -n SpeakAI python=3.12 pip -y
conda run -n SpeakAI python --version
conda run -n SpeakAI python -c "import sys; print(sys.executable)"
```

版本行应显示 `Python 3.12.x`。PyCharm 可选用最后一条命令打印的 `python.exe` 作为项目解释器。下面用 `conda run -n SpeakAI` 从终端执行命令。[Conda 配置](https://docs.conda.io/projects/conda/en/stable/user-guide/configuration/use-condarc.html) · [PyCharm 解释器](https://www.jetbrains.com/help/pycharm/configuring-python-interpreter.html)

## 2. 安装依赖并准备模型

```powershell
$env:PIP_CACHE_DIR = Join-Path $PWD.Path 'local\cache\pip'
conda run -n SpeakAI --no-capture-output python -m pip install -r .\experiments\tts\requirements.txt
conda run -n SpeakAI --no-capture-output python .\experiments\tts\fetch_models.py
```

权重与声音文件在 `local/models/tts/`，下载成功时脚本输出六个文件的大小与 SHA-256。可在同一目录手动放入 [清单](assets.json) 所列文件，再执行实验。Kokoro 权重、音色包和两项 Piper 权重使用上游 SHA-256 比对。Piper 配置文件验证 JSON 结构并记录实际 SHA-256。下载脚本会在校验成功后替换已损坏的文件。[Kokoro 发布资产](https://github.com/thewh1teagle/kokoro-onnx/releases/expanded_assets/model-files-v1.1)

## 3. 先验证两句样例

```powershell
conda run -n SpeakAI --no-capture-output python .\experiments\tts\benchmark.py kokoro --quick
conda run -n SpeakAI --no-capture-output python .\experiments\tts\benchmark.py piper --quick
```

每套应在 `local/audio/tts-benchmark/` 的新子目录保存两个 WAV 和一份 `metrics.json`。分别打开 WAV，核对两句话是否完整并可听清。准备完成后，合成命令只读取本机文件，可以断网复跑。

## 4. 比较两套配置

```powershell
conda run -n SpeakAI --no-capture-output python .\experiments\tts\benchmark.py kokoro
conda run -n SpeakAI --no-capture-output python .\experiments\tts\benchmark.py piper
```

正式运行包括单词、两句验收文、含数字及缩写的句子和自编长段。每种引擎有 16 个用例（2 个音色、4 段输入、2 档速度），每个用例测三次，保存一份代表 WAV。`1.0x` 是正常速度，`0.8x` 是请求的慢速档。两个引擎都使用默认 ONNX 线程设置，分进程运行。

JSON 保存本机平台、包版本、权重与声音文件来源、载入耗时、首次合成、每次耗时、音频秒数和 CPU 进程内存。实时系数 RTF 是每次合成秒数除以对应音频秒数，再取中位数。计时包含合成和 WAV 编码，输出文件写盘在计时区间外。Kokoro 共用一个模型会话，Piper 各音色加载独立会话，两种载入计时都在导入 Python 包后开始。首次合成按每个音色记录，系统文件缓存状态可另记。CPU 基线不测 GPU 显存。

进入核听前，把副本改成匿名编号并保存对应表，先听后揭示标签。给所有核听副本统一加 1 秒前置静音，避免起播时漏听开头。合成时长和 RTF 使用原始文件对应的指标。每个音色可记录字词清晰度、停顿和重音、慢速自然度各 1–5 分及具体问题，另记是否正确读出 `aloud` 和 `3:30`。把耗时与听感合起来选出更适合朗读示范的配置。两句样例成功与否、失败提示、终端截图和复测证据都归入 E002。

## 脚本检查

```powershell
python -m unittest discover -s experiments/tts -p 'test_*.py'
```

测试以确定时长的 WAV 检查保存与指标，并验证模型缺失时的提示和损坏权重刷新。真实音色与合成质量由模型运行和核听验证。
