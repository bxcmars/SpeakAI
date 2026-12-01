# 第一次实验 · 英语示范读音盲听

用项目的两句短文对照 Kokoro 和 Piper 的美式、英式示范读音。首次测试使用 Windows CPU 和默认语速，便于队友在没有独显的电脑上复现。每个引擎每种口音各选一个声音，结论适用于本次音色和短文。

> I usually read aloud after class. It helps me notice the words I miss.

## 运行

在已检出实验分支的仓库根目录打开能识别 `conda` 的 PowerShell 或 Anaconda Prompt。第一次创建环境并安装依赖：

```powershell
conda create -n speakai-tts python=3.11 pip -y
conda run -n speakai-tts python -m pip install -r experiments/tts/requirements.txt
```

准备模型（约 480 MB），然后运行实验：

```powershell
conda run --no-capture-output -n speakai-tts python experiments/tts/models.py
conda run --no-capture-output -n speakai-tts python experiments/tts/compare.py
```

模型保存在 `local/models/tts/`。首条命令可以重跑，会保留已通过校验的文件并重新获取缺失或损坏的文件。模型和依赖齐全后，第二条命令支持断网运行。每次实验在 `local/audio/tts/` 下新建目录，终端会打印路径。

## 听什么，怎样验收

1. 打开本次目录。比较 `US-A.wav` 和 `US-B.wav`，再比较 `UK-A.wav` 和 `UK-B.wav`。两名听者分别填写一份 `listening.csv`，用同一批样音比较。
2. 核听 **read aloud** 是否清楚、**after class** 后面的句界是否自然，以及第二句 **the words I miss** 是否完整。每组写下首选和一个听得出的理由。
3. 填完再打开 `results.json`，查看随机样音编号对应的引擎、音色、软件版本、权重指纹和设备。通过条件是 `status` 为 `complete`、四个 WAV 均可播放、报告中都有音频时长和两轮计时。失败时保留原始终端错误与已有输出。
4. 把实际配置、每组听感、最慢样音的等待时间和一次复测结果附入周报。队友在自己的机器上复现时单独记录其耗时。

| 字段 | 如何理解 |
| --- | --- |
| `load_s` | 新进程内导入引擎并加载本机模型的时长 |
| `first_ready_s` | 从开始加载到首次合成整段 WAV 的时长，排除新建进程与写盘 |
| `first.render_s`、`warm.render_s` | 同一模型在进程内第一次与第二次合成的耗时，两轮都包含内存中的 WAV 编码 |
| `rtf` | 本轮合成耗时除以本轮音频时长，小于 1 表示生成时间短于播放时间 |
| `peak_working_set_mib` | Windows 单个声音测试进程的峰值工作集，包含解释器和引擎，单位 MiB |

每个声音使用独立进程，第二轮复用已加载的模型。首次计时可能受 Windows 文件缓存影响。此次选用 CPU 执行，显存对比留给 GPU 实验。

## 模型与声音来源

| 引擎 | 版本与声音 | 上游材料 |
| --- | --- | --- |
| Kokoro ONNX | Python 包 0.6.1，模型文件发布标记 model-files-v1.1，美音 af_sarah、英音 bf_emma | [封装与许可证](https://github.com/thewh1teagle/kokoro-onnx)、[本次模型与声音包](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.1)、[原模型卡与许可](https://huggingface.co/hexgrad/Kokoro-82M)、[音色说明](https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md) |
| Piper | Python 包 1.8.0，声音库 v1.0.0，美音 lessac-medium、英音 alba-medium | [引擎与许可证](https://github.com/OHF-Voice/piper1-gpl)、[Lessac 数据来源与许可](https://huggingface.co/rhasspy/piper-voices/blob/v1.0.0/en/en_US/lessac/medium/MODEL_CARD)、[Alba 数据来源与许可](https://huggingface.co/rhasspy/piper-voices/tree/v1.0.0/en/en_GB/alba/medium) |

下载时校验四个二进制文件的上游 SHA-256，并检查两份 Piper JSON 配置。运行时再校验并将全部六个文件的实际 SHA-256 写入结果。代码仓库仅保存实验脚本和依赖表。
