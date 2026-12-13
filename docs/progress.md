# SpeakAI 实践过程记录

开发时按一次实际工作留一条记录，教学周结束时再用这些条目追加 Word 周报。记录从仓库准备开始，涵盖调研、实验、应用开发、优化、部署和演示准备。

## 截图与操作证据

1. 在 Codex 对话中按 `Win + Shift + S`，截取真实问题和对应答复。关键错误的追问、方案比较或代码修改建议值得单独截一张。长对话分段截，让提示词、现象与回复可读。
2. 把原图保存到项目的 `local/evidence/`。名称含条目 ID 和截图内容，例如 `E001-01-codex-design.png`。各次实验把终端输出、失败现场、复测和网页效果关联到同一个条目。终端截图保留命令与结果，交互原图保存在本机，汇报使用核对过的脱敏副本。
3. 每个阶段保留能复现的命令、样本编号、代码提交和中间成果。记录实际失败、采用或放弃的替代方案以及复测结果。仍待验证的项目标明状态。日常截图由操作人现场保存。
4. 第 14–16 教学周按实际日期归档。收到「做报告」后，选择本周条目和有代表性的交互截图，追加到同一份 Word 的末尾。PPT 用逐周进展和少量完整案例串起整个项目。
5. 每次阶段收尾都更新本页，写明提交、输入、实际结论和待人工验收项。原始界面截图、由实验日志制作的复盘图以及对话文字摘录分别标注来源。

## 记录字段

| 字段 | 内容 |
| --- | --- |
| 时间和版本 | 日期、已确认的教学周、分支/提交、环境与关键依赖 |
| 工作与中间成果 | 本次处理什么，沉淀的文件、PR、原型或可操作功能 |
| 问题和线索 | 输入、命令或复现路径、预期和实际、排查依据 |
| AI 辅助与取舍 | 实际提示词主题、建议、人工核实或拒绝理由、采用的修改 |
| 验证 | 复测输入、实际输出、指标单位、是否通过、待人工核对项 |
| 证据 | 截图编号、日志路径、原始和复测结果对应关系 |

## E001 · 2026-12-02 · 仓库与方案基线

- 版本为 `main` 的 `388a8946a88bb879b60408b10942bc6169091673`，远端配置为 `bxcmars/SpeakAI`。现有三次提交中包含仓库准备 PR。两份原始资料当前为本地未跟踪文件。
- 已运行 `git status -sb`、`git rev-parse HEAD`、`git diff --check`、`git check-ignore -v -- local/audio/attempt.wav local/models/model.onnx`。两个示例路径均命中 `/local/` 忽略规则。检查时已有 README 中的两句验收短文。
- Conda 报告版本 `26.9.4`，`nvidia-smi` 识别到 NVIDIA GeForce RTX 4060 Laptop GPU，显存 8188 MiB，驱动 551.83。模型实验与主流程运行状态为待验证。
- Codex 核对了需求稿、课程 Word 正文及其评分表原图，并比较了 TTS、ASR 与声学技术路线。设计采用先验证本地语音模型、再接入网页的顺序，保留 `aloud` 漏读与回听作为跨阶段的验收用例。[实施设计](superpowers/specs/2026-12-02-speakai-design.md)
- 本次 AI 交互截图记录提出 SpeakAI 项目需求并获得实施方案的过程，保留实际提问和 AI 给出的方案。建议保存为 `local/evidence/E001-01-codex-design.png`，状态待采集。技术来源和课程材料清单见实施设计。

## E002 · 2026-12-02 · TTS CPU 对照实验准备

- 已生成 [实验脚本和操作说明](../experiments/tts/README.md)。Kokoro ONNX 0.6.1 与 Piper TTS 1.8.0 各选一个美式和一个英式音色。两套模型用同批文本对照，以正常和慢速两档分别记录各次耗时、WAV 时长和实时系数。配置、样音和核听结果用于后续选型。
- 开发中先用 `python -m unittest discover -s experiments/tts -p 'test_*.py'` 验证缺失入口的失败，再实现脚本。Windows 沙箱拒绝访问 `TemporaryDirectory()` 创建的测试目录，将 `TMP`、`TEMP` 指向项目缓存后复测仍失败。直接在项目缓存内创建目录的对照操作通过，因此改用该方式创建测试夹具，使用 Python 3.12 再跑时两项通过。
- 另用本地样本验证下载逻辑，文件字节一致时保存，SHA-256 不符时拒绝并清理暂存文件。审阅发现非空的损坏权重会在重试时被跳过，先复现，再改为复用前先校验、重新下载通过后替换。载入计时移到导入依赖后，Piper 文件使用固定提交。
- PyCharm 的 PowerShell 终端将下载缓存和模型放在项目的 `local/`。Git 已验证这些路径及预定的样音和证据目录均受 `/local/` 规则忽略。实验环境改用 Miniconda `envs` 目录中的命名环境 `speakai-tts`。
- 首次创建环境时，Conda 的历史记录显示实际接收到 `create --prefix python=3.12 pip -y`，环境建在仓库根目录的 `python=3.12/`。以 `conda info --envs` 和 `conda-meta/history` 定位。操作说明改用 `conda create -n speakai-tts python=3.12 pip -y`，复查时误建目录已移除。
- 新环境通过验证。`python --version` 输出 `Python 3.12.16`，`python -c "import sys; print(sys.executable)"` 输出 `D:\miniconda3\envs\speakai-tts\python.exe`。操作截图保存至 `local/evidence/E002-02-conda-ready.png`。
- `python -m pip install -r .\experiments\tts\requirements.txt` 完成，`python -m pip check` 返回 `No broken requirements found.`。复核 Kokoro ONNX 0.6.1 和 Piper TTS 1.8.0 可以导入，ONNX Runtime 1.32.0 有 `CPUExecutionProvider`，psutil 版本为 7.2.2。安装截图保存至 `local/evidence/E002-03-deps-ready.png`。
- 2026-12-03 在 PyCharm 使用 `speakai-tts` 解释器运行 `experiments/tts/fetch_models.py`，退出码为 0。复核 `local/models/tts/` 下 6 个文件。Kokoro 权重、音色包及两项 Piper 权重与清单中的 SHA-256 一致，两个 Piper 配置通过 JSON 结构检查并记录了 SHA-256。下载截图保存至 `local/evidence/E002-04-models-ready.png`。两组实际合成和核听待执行。
- 2026-12-03 运行 `python .\experiments\tts\benchmark.py kokoro --quick`，输入 README 两句短文，设备为 `CPUExecutionProvider`。基线提交 `388a8946a88bb879b60408b10942bc6169091673`，实验脚本位于当前工作区。输出目录 `local/audio/tts-benchmark/kokoro-20261203T054415991057Z/` 生成两份可解码的 24 kHz 单声道 WAV 和 `metrics.json`。模型加载 0.813 秒。美式 `af_heart` 样音 4.457 秒，首次合成 1.962 秒，随后一次 0.745 秒。英式 `bf_emma` 样音 4.501 秒，首次合成 1.013 秒，随后一次 0.816 秒。运行截图保存至 `local/evidence/E002-05-kokoro-first-run.png`，完整输出以磁盘文件为准。
- 快速试听确认两份 Kokoro 样音均读全两句，`aloud` 都清楚。用户觉得文件列表上方的一份听起来更快。这是初次试听的语速感受，正式盲听待进行。
- 2026-12-03 运行 `python .\experiments\tts\benchmark.py piper --quick`，与 Kokoro 使用相同的两句短文和 CPU。基线提交 `388a8946a88bb879b60408b10942bc6169091673`，实验脚本位于当前工作区。输出 `local/audio/tts-benchmark/piper-20261203T055134671552Z/` 内含两份可解码的 22.05 kHz 单声道 WAV 和 `metrics.json`。美式 `en_US-ljspeech-medium` 样音 4.911 秒，模型加载 0.635 秒，首次合成 0.190 秒，随后一次 0.109 秒。英式 `en_GB-alba-medium` 样音 4.876 秒，模型加载 0.492 秒，首次合成 0.125 秒，随后一次 0.122 秒。
- 初次试听时，两份 Piper 样音都听不到开头的主语，听感接近从 `usually` 的末尾开始。核对实验输入为完整短文，两套音色的 Piper 音素序列均以 `I` 对应的 `aɪ` 开头。原 WAV 开头有音频信号，需通过试听确认实际读音。为定位问题，给两份原音各加 1 秒前置静音，逐字节核对静音之后的音频采样与原 WAV 一致。诊断数据保存在 `local/evidence/E002-06-piper-onset-diagnostic.json`，对照文件保存在 `local/audio/tts-diagnostics/piper-20261203T055134671552Z-leading-silence/`，待在相同播放器中复听。
- 用户复听两份带前置静音的对照后，均能听到开头的 `I usually`。已复核两份原 WAV 的 SHA-256 与诊断记录一致，附加静音之后的采样与原件完全相同。可确定漏听发生在起播环节。正式盲听统一使用加 1 秒前置静音的匿名副本，合成时长和 RTF 继续使用原始文件对应的指标。
- 2026-12-03 在 `speakai-tts` 环境依次运行 `python .\experiments\tts\benchmark.py kokoro`、`python .\experiments\tts\benchmark.py piper`。基线提交 `388a8946a88bb879b60408b10942bc6169091673`，实验脚本位于当前工作区。复核 `kokoro-20261203T060003329439Z` 和 `piper-20261203T060137124766Z` 中各有 16 份可解码的 WAV 与 `metrics.json`。两套均覆盖同样的 4 类文本、2 个口音类别和 2 档速度，每个用例有 3 次计时。执行截图为 `local/evidence/E002-07-tts-full-runs.png`。
- 完整 CPU 实验中，16 个用例的 RTF 中位数分别为 Kokoro 0.1782、Piper 0.0233。进程峰值工作集分别约 1,594 MiB、363 MiB。RTF 为合成耗时除以该次音频时长，越小表示每秒音频生成所用时间越短。原始指标汇总在 `local/evidence/E002-09-tts-cpu-summary.json`，听感评估待补。
- 已在 `local/audio/tts-blind/20261203-cpu-full/` 准备 16 组匿名 A/B 样音及 `核听记录.md`。每组按文本、口音类别与速度设置配对，A/B 对应引擎随机分配。复核了 32 份试听副本，去掉前置 1 秒静音后，PCM 采样均与原始 WAV 一致。编号映射独立保存在本机，待评分完成后揭示。
- 第 01 组为两句短文的美式正常速度样音。试听反馈偏好 A，两份流畅度接近，B 听起来非常不自然。结果已记入核听表。
- 第 02 组为同一短文的美式慢速样音。试听反馈偏好 B，已记入核听表。
- 同一短文的英式样音中，第 03 组正常速度和第 04 组慢速均偏好 A。两组已记入核听表。
- 单词 `aloud` 的盲听记录为 05 组 A、06 组 B、07 组 A 可以接受。第 08 组为英式慢速，A、B 都听起来不太正常，标为均不理想，具体听感待复核。
- 数字和缩写用例中，第 09 组和第 11 组偏好 A。第 10 组 A 后半段不自然，B 读到 `3:30` 明显卡顿。第 12 组两份语速均不均匀。第 10、12 组记录现象，偏好栏暂空。
- 长段落盲听记录为 13 B、14 A、15 A、16 A。揭晓编号后，13、14、16 组偏好 Kokoro，15 组（英式正常速度）偏好 Piper。
- 16 组已完成单人盲听。12 组有明确偏好，Kokoro 10 组、Piper 2 组。第 07 组只记录 Kokoro 可接受，第 08 组两份均不理想，第 10、12 组只记录现象。两句验收短文的 4 组全部偏好 Kokoro。完整揭晓表已放入本机 `核听记录.md`。
- 应用示范音首选 Kokoro ONNX，Piper 保留为 CPU 速度与内存的对照候选。选型依据是当前音色和文本下的核听，以及 Kokoro 0.1782 的 CPU RTF 中位数。优先使用正常速度。对 `3:30` 等文本的慢速卡顿、英式慢速独词的不自然和英式慢速语速不均，保留原用例用于后续检验文本规范化与播放器慢放。
- 本轮收尾检查记录分支 `codex/tts-benchmark` 和 `git rev-parse HEAD` 输出 `388a8946a88bb879b60408b10942bc6169091673`。在 `speakai-tts` 环境运行 `python -m unittest discover -s experiments/tts -p 'test_*.py'`，三项通过。`git diff --check` 通过，README 的两条忽略规则示例均命中 `/local/`。
- 可将围绕 TTS 候选、对比口径或真实排错的交互截图保存为 `local/evidence/E002-01-codex-tts.png`。将首次合成的终端结果和 WAV 对应的运行目录归入 E002，截图待采集。

## E003 · 2026-12-03 · ASR 词级时间首轮实验

- 首批真人输入为 R01（完整读两句）和 R02（只漏读 `aloud`）。两套引擎使用同一份归一化 PCM。脚本分别按实际朗读词序计算 WER、按完整文章定位疑似漏读，并根据有时间的相邻词截取回听片段。[ASR 实验指南](../experiments/asr/README.md)
- 按用户确认沿用 `speakai-tts` Conda 环境和 `local/models/` 根目录。ASR 候选为 faster-whisper 1.2.1 与 whisper.cpp b5907，对照模型均为 Whisper base.en。下载步骤记录了固定来源、许可与 SHA-256。当前仅完成实验代码与操作准备。
- 在 `codex/tts-benchmark` 工作区使用基线提交 `388a8946a88bb879b60408b10942bc6169091673`。在现有 Python 3.12 环境执行 `python -B -m unittest discover -s experiments/asr -p 'test_*.py'` 和对应的 TTS 测试，分别通过 7 项、3 项。用本地构造的 PCM 文件运行 `benchmark.py --check-inputs`，两个样例均通过。对缺失模型和重复编号的输入均返回退出码 2。当前环境 `pip check` 通过。
- 用户自己的 R01、R02、ASR 依赖和模型仍待准备。待实测项包括本机转写、词级时间、漏词片段回听、手工词界误差，以及加入 ASR 依赖后的 TTS 复测。实际操作截图可放在 `local/evidence/`，用 E003 编号归档。
- 2026-12-03 按用户要求离线将共用环境改名为 `SpeakAI`。`conda run -n SpeakAI` 使用 `D:\miniconda3\envs\SpeakAI\python.exe`（Python 3.12.16），PyCharm 的项目解释器同步到该路径。`pip check` 通过，TTS 和 ASR 脚本测试分别通过 3 项、7 项。Kokoro 与 Piper 使用已有权重分别完成 CPU 快速合成，各保存两份 WAV 到 `local/audio/tts-diagnostics/conda-rename-20261203/`。
- 用户在 PyCharm 保存两条 M4A 录音后，运行 `python .\experiments\asr\benchmark.py --check-inputs`。复跑确认 R01 为 88,561 字节，R02 为 86,878 字节，两份均含音轨，容器时长分别约 10.35 秒与 10.05 秒。终端截图归档为 `local/evidence/E003-02-asr-inputs-ready.png`。朗读内容、词级时间和回听片段待运行 ASR 后独立核对。
- 用户在 `SpeakAI` 环境安装 faster-whisper 1.2.1、CTranslate2 4.9.1、PyAV 19.0.2 和 Hugging Face Hub 2.5.0。复核 `pip check` 和两个 TTS 引擎的导入正常。安装截图归档为 `local/evidence/E003-03-asr-deps-ready.png`。
- 实际解码复现 `TypeError: open() got an unexpected keyword argument 'metadata_errors'`。查明 PyAV 19 移除了 faster-whisper 1.2.1 内置解码器使用的参数。实验改用 PyAV 生成共用 PCM，并向 faster-whisper 传入 WAV 中的样本数组。两条真人录音复测均生成单声道、16 位、16 kHz PCM，时长分别为 10.30 秒和 10.00 秒。ASR 测试 9 项、TTS 测试 3 项通过。模型仍待准备，实际转写与词级时间待验证。[PyAV 19 发布记录](https://github.com/PyAV-Org/PyAV/releases/tag/v19.0.0)
- 用户下载了 Systran 的 faster-whisper base.en 模型，固定版本 `3d3d5dee26484f91867d81cb899cfcf72b96be6c`，权重采用 MIT 许可。4 个模型文件均在 `local/models/asr/faster-whisper-base.en/`。复核 `model.bin` 的 SHA-256 为 `2a166925539a16005f14ff328359f9b9adb9dc4fb631bb3b227526862e93e2ef`，与清单一致。终端截图归档为 `local/evidence/E003-04-faster-whisper-model-ready.png`。[模型及校验来源](../experiments/asr/README.md#2-准备共用环境与本机模型)
- 在 Windows 11（内部版本 22631）的 `SpeakAI` 环境运行 `python -B .\experiments\asr\benchmark.py --engine faster-whisper`。工作区基线为 `388a8946a88bb879b60408b10942bc6169091673`。首轮执行到写报告时失败。复现确认实际返回的 NumPy 时间戳使有效词数成为 `numpy.int64`，触发 `Object of type int64 is not JSON serializable`。回归测试先复现，再在 faster-whisper 接口将时间戳转换为 Python 浮点数。首次失败的产物保存在 `local/audio/asr/runs/20261203T150248833318Z/`。
- 同一命令以本地模型重跑，设置为英语、CPU 四线程、float32、搜索宽度 5。两次运行的输入 PCM 逐字节一致。成功产物位于 `local/audio/asr/runs/20261203T150432963306Z/`，含两份归一化 WAV、`metrics.json` 和一份 R02 回听片段。模型加载 0.354 秒，R01 和 R02 的转写分别用时 0.595 秒、0.548 秒。
- R01 的转写出现 `read a lot of the class`，原文 `aloud` 对齐为替换，有效词时间 16/16，按预期朗读文本计算的词错误率为 42.9%（2 个增词、4 个替换）。R02 的 `aloud` 对齐为删除，有效词时间 13/13，词错误率为 15.4%（2 个替换）。R02 片段对应 1.68 至 3.24 秒，已验证 24,960 帧与归一化录音的对应采样一致。仍需人工确认 R01 实读的 `aloud`、R02 片段的两个词是否完整，以及模型词界偏差。随后用同一录音做 whisper.cpp 对照。
- ASR 回归测试 10 项、TTS 回归测试 3 项、`pip check` 均通过。安装 ASR 依赖后，以同一环境复跑 `python -B .\experiments\tts\benchmark.py <引擎> --quick --output .\local\audio\tts-diagnostics\asr-deps-regression-20261203`。Kokoro 的沙箱调用在 eSpeak 临时 DLL 写入时报权限错误，使用本机执行并把临时目录指定到 `local/cache/` 后通过。Kokoro 与 Piper 各保存两份 WAV 和计时文件。
- 用户回听确认 R01 原录音能听到 `aloud`，首轮结果是 ASR 识别错误。R02 首轮片段的 `read` 正常，`after` 后半截被切掉，原片段未通过回放验收。
- 回放终点在模型估计的 `after` 词尾后多保留 0.30 秒，并限制在录音时长以内。重新运行 `python -B .\experiments\asr\benchmark.py --engine faster-whisper`，产物保存到 `local/audio/asr/runs/20261203T152654471147Z/`。两条录音的 PCM、转写和原始词界与上轮一致。R02 新片段覆盖 1.68 至 3.54 秒，核对了旧片段和新增尾部与源 PCM 的采样。ASR 11 项、TTS 3 项测试和 `pip check` 通过，新片段待人工复听。
- 经用户确认，使用 PowerShell 中的 `curl.exe` 将 GGML base.en 权重与 whisper.cpp b5907 的 Windows CPU x64 包下载到项目 `local/`。两项 SHA-256 与实验指南一致。解压后的 `local/tools/asr/b5907/Release/whisper-cli.exe --version` 返回 `1.9.6`。[发布来源、许可与 SHA-256](../experiments/asr/README.md#2-准备共用环境与本机模型)
- 在相同 Windows `SpeakAI` 环境运行 `python -B .\experiments\asr\benchmark.py --engine both --assets-dir D:\Homework\SpeakAI\local --cpp-executable D:\Homework\SpeakAI\local\tools\asr\b5907\Release\whisper-cli.exe`。基线为 `388a8946a88bb879b60408b10942bc6169091673`，沿用 R01、R02 的 16 kHz PCM，逐字节确认与前两次相同。完整产物位于 `local/audio/asr/runs/20261203T152910546674Z/`，含指标、原始 CLI 输出与两份 R02 片段。
- 两套引擎在 R01 上均转写为 `read a lot of the class`，`aloud` 对齐为替换，词错误率均为 42.9%。R02 的 `aloud` 均对齐为删除。faster-whisper 的词错误率为 15.4%，whisper.cpp 为 23.1%，后者多识别一个 `to`。两套在 R01 的有效词时间均为 16/16，在 R02 分别为 13/13、14/14。faster-whisper 加载 0.374 秒，两条转写分别为 0.657 和 0.660 秒。whisper.cpp 两次 CLI 用时为 0.956 和 1.081 秒，含加载。
- R02 的 faster-whisper 与 whisper.cpp 回放分别覆盖 1.68–3.54 秒、1.69–3.71 秒，与原录音对应区间的 PCM 逐字节一致。用户复听确认，两份都能完整听到 `read after`，末尾带入少量 `class` 的开头。本样例的漏读回放通过。词界误差仍需独立人工标注后计算。
- 2026-12-04 使用 Audacity 4.0.2 对 R02 的前 5 秒进行人工标注。标注副本与对照实验的 PCM 使用相同的时间零点和采样。用户给出的 `read`（第 3 词）为 2.24–2.86 秒，`after`（第 4 词）为 3.02–3.46 秒，记录于 `local/data/asr/R02-word-boundaries.csv`。
- 在 `SpeakAI` 环境运行 `python -B .\experiments\asr\benchmark.py --engine both --assets-dir .\local --cpp-executable .\local\tools\asr\b5907\Release\whisper-cli.exe --labels .\local\data\asr\R02-word-boundaries.csv`。基线为 `388a8946a88bb879b60408b10942bc6169091673`，输出为 `local/audio/asr/runs/20261203T161208128593Z/metrics.json`。复核两次对照的 PCM、转写、模型词界与漏读结果一致。
- 两套引擎均匹配到 R02 标注的两个词，覆盖率为 2/2，两个词的模型起点和终点均早于人工标注。faster-whisper 的词首和词尾平均绝对误差分别为 0.59 秒、0.34 秒，whisper.cpp 分别为 0.58 秒、0.25 秒。faster-whisper 的 `after` 估计结束于 3.24 秒，比标注的 3.46 秒早 0.22 秒，与首版回听截掉词尾的现象一致。本次误差计算范围限于 R02 的两个标注词。
- 2026-12-04 准备真人替换样例 R03。沿用两句验收短文，只将第二句的 `notice` 改读为 `count`。脚本支持 `--sample R03`，在 `article_differences` 中记录原文位置和识别词。先用 Piper 美式音色合成 R03 并跑通两套引擎。两套均识别到 `count`，报告原文第 10 词为替换，按合成文本计算的 WER 均为 0。合成检查产物在 `local/audio/asr/synthetic/r03-piper/runs/20261203T161735461563Z/`，真人录音待收集。
- 基线 `388a8946a88bb879b60408b10942bc6169091673`。ASR 12 项与 TTS 3 项测试通过。用 R01、R02 和 R02 词界 CSV 复跑默认对照，验证输入 PCM、转写、词级时间、词错误率、词界偏差和漏词回放结果与上轮一致。复跑产物在 `local/audio/asr/runs/20261203T161654780904Z/`。[R03 录制和运行说明](../experiments/asr/README.md#4-真人替换样例-r03)
- 2026-12-04 检查真人 `R03.m4a`，文件大小 84,119 字节，归一化为 9.70 秒的 16 kHz 单声道 PCM。基线为 `388a8946a88bb879b60408b10942bc6169091673`。在 `SpeakAI` 环境运行 `python -B .\experiments\asr\benchmark.py --sample R03 --engine both --cpp-executable .\local\tools\asr\b5907\Release\whisper-cli.exe`，实际输出位于 `local/audio/asr/runs/20261203T170854514893Z/`。
- R03 真人替换验收中，faster-whisper 将原文第 10 词 `notice` 对齐到 `count`，估计区间为 5.80–6.18 秒，目标替换通过。whisper.cpp 将同一位置对齐到 `kinda`，未正确识别用户计划读出的 `count`。按预期朗读文本计算，整条录音的 WER 分别为 42.9% 与 57.1%。两套均将第一句的 `read aloud after class` 转写为 `read a lot of the class`。faster-whisper 加载 0.345 秒、转写 0.715 秒，whisper.cpp 含加载用时 0.874 秒。
- 准备 R04 验证第二句连续朗读两次 `notice`。先以 Piper 美式音色生成 5.178 秒合成样音，并用 `--sample R04` 在独立输入、输出目录运行两套引擎。faster-whisper 输出相邻的两个 `notice`，相对原文保留一个增词。whisper.cpp 只输出一个 `notice`。合成检查产物在 `local/audio/asr/synthetic/r04-piper/runs/20261203T171738565541Z/`，真人结果待实测。ASR 13 项和 TTS 3 项测试通过。[R04 录制和运行说明](../experiments/asr/README.md#5-真人重复样例-r04)
- 2026-12-04 将用户提供的 `R04.m4a` 复制到本机实验输入目录，校验 SHA-256 一致。文件 108,548 字节，归一化为 12.60 秒的 16 kHz 单声道 PCM。在 `SpeakAI` 中运行 `python -B .\experiments\asr\benchmark.py --sample R04 --engine both --cpp-executable .\local\tools\asr\b5907\Release\whisper-cli.exe`，基线为 `388a8946a88bb879b60408b10942bc6169091673`。首轮结果位于 `local/audio/asr/runs/20261204T062750364607Z/`。
- 两套引擎均输出相邻的两个 `notice`。整段转写结尾与预设稿存在差异，按预设朗读文本计算的 WER 均为 33.3%。原文编辑距离对齐把第二个 `notice` 当作对 `the` 的替换。faster-whisper 加载 0.829 秒、转写 1.062 秒，whisper.cpp 含加载用时 1.140 秒。
- 实验脚本补充 `repetitions` 结果。相邻同词在原文中须对齐到一个匹配位置，各词须有有效且互不重叠的录音区间。重跑同一命令，输出位于 `local/audio/asr/runs/20261204T063021869105Z/`。PCM、转写、WER 与原文对齐均与首轮一致。两引擎均记录原文第 10 词 `notice` 的疑似重复，合计回听范围分别为 6.56–8.14 秒和 6.93–8.80 秒。已从原 PCM 截取 6.36–9.10 秒的 `R04-notice-review.wav` 供人工回听。ASR 16 项、TTS 3 项测试通过。
- 准备 R05 验证多读一个不同词，在第二句的 `me` 后加入 `quickly`。用 Piper 美式音色合成 5.433 秒样音后，两个引擎均识别到 `quickly`，原文对齐报告为增读。合成检查产物位于 `local/audio/asr/synthetic/r05-piper/runs/20261204T063023807040Z/`，真人录音待收集。[R05 录制和运行说明](../experiments/asr/README.md#6-真人增读样例-r05)
- 2026-12-04 将用户提供的 `R05.m4a` 复制到本机输入目录，校验 SHA-256 一致。文件 95,126 字节，归一化为 11.30 秒的 16 kHz 单声道 PCM。在 `SpeakAI` 环境运行 `python -B .\experiments\asr\benchmark.py --sample R05 --engine both --cpp-executable .\local\tools\asr\b5907\Release\whisper-cli.exe`。基线为 `388a8946a88bb879b60408b10942bc6169091673`，结果位于 `local/audio/asr/runs/20261204T070012287559Z/`。
- R05 的两套引擎均输出 `me quickly notice`，并将 `quickly` 标为相对原文的增读。`quickly` 的时间分别为 6.10–6.88 秒和 6.75–7.28 秒。整段转写与预设稿有其他差异，按预设朗读文本计算的 WER 均为 66.7%（3 个增词、7 个替换）。faster-whisper 加载 0.634 秒、转写 1.080 秒，whisper.cpp 含加载用时 0.925 秒。保存原录音 5.49–8.11 秒为同目录下的 `R05-quickly-review.wav`，复核了对应采样，人工回听待做。
- 为 R06 增加与 R02 相同的预期朗读稿。对 `local/audio/asr/runs/20261203T161208128593Z/R02.wav` 做受控混噪。NumPy 2.5.5 的 `default_rng(606).standard_normal` 生成同长度白噪声，按整段语音和噪声的均方根比缩放到 10 dB。混合后共同乘 0.952285 的增益，四舍五入至 16 位 PCM。实测信噪比 10.000 dB，时长 10.00 秒。
- 在 `SpeakAI` 环境执行 `python -B .\experiments\asr\benchmark.py --sample R06 --input-dir .\local\audio\asr\noise-control\r02-10db --output-dir .\local\audio\asr\noise-control\r02-10db\runs --cpp-executable .\local\tools\asr\b5907\Release\whisper-cli.exe`。结果在 `local/audio/asr/noise-control/r02-10db/runs/20261204T070155486044Z/`。相对无额外混噪的 R02，faster-whisper 的 WER 从 15.4% 升到 38.5%，whisper.cpp 从 23.1% 升到 61.5%。两套都把 `aloud` 对齐成替换，均没有生成漏读回放片段。ASR 17 项、TTS 3 项测试通过。下一条采集实际背景声下的真人 R06，核对漏读与回放能否保留。[R06 录制说明](../experiments/asr/README.md#7-真人背景噪声样例-r06)
- 2026-12-04 将用户提供的真人 `R06.m4a` 复制到本机实验输入目录，校验 SHA-256 一致。文件 87,954 字节，归一化为 10.30 秒的 16 kHz 单声道 PCM。基线为 `388a8946a88bb879b60408b10942bc6169091673`。在同一 `SpeakAI` 环境运行 `python -B .\experiments\asr\benchmark.py --sample R06 --engine both --cpp-executable .\local\tools\asr\b5907\Release\whisper-cli.exe`，结果位于 `local/audio/asr/runs/20261204T074730058473Z/`。
- 真实背景声样例 R06 中，两套都将 `aloud` 对齐为删除。faster-whisper 转写与预设朗读稿一致，WER 为 0%，生成 1.60–3.06 秒的回放。whisper.cpp 将第二句末尾转写为 `what I mean`，WER 为 23.1%，生成 1.45–3.37 秒的回放。两份回放的 PCM 与原录音对应采样逐字节一致，待人工核听是否完整包含 `read after`。faster-whisper 加载 0.335 秒、转写 0.619 秒，whisper.cpp 含加载用时 0.873 秒。R06 与 R02 为不同次录音，真实背景声信噪比未测量。
- 使用 Piper `en_US-ljspeech-medium` 以正常语速生成两条独立合成样例，R01 读完整原文，R02 略去 `aloud`，原始音频分别为 4.923 和 4.621 秒。在同一基线运行 `python -B .\experiments\asr\benchmark.py --input-dir .\local\audio\asr\synthetic\r01-r02-piper --output-dir .\local\audio\asr\synthetic\r01-r02-piper\runs --cpp-executable .\local\tools\asr\b5907\Release\whisper-cli.exe`。产物位于合成目录下的 `runs/20261204T074814634887Z/`。两套对两条的 WER 均为 0%，R01 的 `aloud` 都匹配，R02 都判为删除并生成回放。已核对片段采样，合成对照结果独立于真人样例。
- 2026-12-04 用户复听 R06 两份短回放，均只能听到 `after` 的前半部分。两引擎估计的 `after` 词尾分别为 2.76 秒和 3.07 秒，原回放终点为 3.06 秒、3.37 秒。原音在 3.37 秒后仍有明显音频信号，词尾位置以人工复听核对。
- 新增漏读扩展回放。若有下一句的有效起点，扩展到起点前 0.10 秒。否则使用第一句末词 `class` 的有效终点并留 0.30 秒，以录音时长为上限。本机基线为 `388a8946a88bb879b60408b10942bc6169091673`，重跑 `python -B .\experiments\asr\benchmark.py --sample R06 --engine both --cpp-executable .\local\tools\asr\b5907\Release\whisper-cli.exe`，产物在 `local/audio/asr/runs/20261204T081137031472Z/`。两个扩展回放分别覆盖 1.60–4.18 秒和 1.45–4.13 秒，逐字节核对 PCM 与源区间一致，人工复听待做。R01/R02 带标注对照复跑确认原有转写、词界、WER 和短回放一致。ASR 19 项、TTS 3 项测试通过。
- 用户复听 R06 扩展回放，确认 `after` 和后面的 `class` 均完整。本样例的扩展回放通过核听，`class` 作为漏词后文一并保留。
- 汇总 R01–R06 的真人录音，按预设朗读稿的 84 词计，faster-whisper 有 29 个词错误（34.5%），whisper.cpp 有 35 个词错误（41.7%）。汇总前逐条确认录音哈希与报告一致。按本批同一说话人的样例，faster-whisper 暂作为后续主流程的 ASR 首选，whisper.cpp 继续用于对照。R01 的 `aloud` 识别错误与 10 dB 白噪声下的漏检是已记录的边界。

## E004 · 2026-12-04 · 句间停顿可行性初测

- 在同一 Windows `SpeakAI` 环境中使用 faster-whisper 1.2.1 随包提供的 Silero VAD v6 ONNX，运行时为 ONNX Runtime 1.32.0 CPU。以 ASR 实验的 R02 和 R06 归一化真人 PCM 为输入，基线为 `388a8946a88bb879b60408b10942bc6169091673`。模型文件 SHA-256 为 `4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2`。
- 用 `SpeakAI` 的 `python -B -` 执行本机初测，读入 16 kHz 单声道 PCM16 并除以 32768 转为 `float32`，调用 `get_speech_timestamps(audio, VadOptions(threshold=0.50, neg_threshold=0.35, min_speech_duration_ms=120, min_silence_duration_ms=350, speech_pad_ms=0), sampling_rate=16000)`。将相邻语音段之间的间隔记为待核对的停顿，每段回放在两侧各保留 0.35 秒原录音。
- R02 检出一处内部停顿，4.224–4.608 秒，长 0.384 秒。R06 检出一处内部停顿，3.744–4.224 秒，长 0.480 秒。结果与原音回放保存在 `local/audio/pronunciation/pauses/20261204T082446069554Z/`。已核对回放采样。后续人工确认两处是否位于 `class` 到 `It` 的句间交界，并标注停顿边界以计算误差。WebRTC VAD 对照与音素级证据待验证。
- 用户在停顿回放中听到 `class` 的后半部分和下一句的 `It`，确认回放覆盖句间交界。为核对检测边界，在 `local/audio/pronunciation/pauses/annotation/R06-first-5-seconds-for-pause.wav` 准备 R06 的前 5 秒供 Audacity 标注，时间零点与原实验录音一致。待标记 `class` 结束至 `It` 开始的区间。
- 用户在 Audacity 为 R06 标注句间停顿 **3.71–4.18 秒**，持续 0.470 秒，记录于 `local/data/pronunciation/pause-boundaries.csv`。与同一次录音的 Silero VAD 输出 3.744–4.224 秒比较，检测起点晚 34 毫秒，终点晚 44 毫秒，持续时间多 10 毫秒。误差按检测值减人工标注值计算，本次覆盖 R06 的一处停顿。接着以同一方法标注 R02。
- 用户在同一口径下标注 R02 的句间停顿 **4.23–4.59 秒**，持续 0.360 秒，已加入两条录音的人工标注 CSV。Silero VAD 在 R02 的起点早 6 毫秒、终点晚 18 毫秒，持续时间多 24 毫秒。R02、R06 两条的起点、终点和时长平均绝对误差分别为 20、31、17 毫秒。核对基线 `388a8946a88bb879b60408b10942bc6169091673`，误差范围为两处人工标注的句间停顿。
- WebRTC 对照沿用 Windows `SpeakAI` 的 Python 3.12.16 和 CPU。使用用户确认的 `local/cache/webrtcvad/` 保存 CPython 3.12 Windows x64 安装包，校验 SHA-256 `a085ee7fa3f96ac7985ef0c1e3194e4c9c544cc9a0579b6dbd12c84d610271cc` 后通过 `python -B -m pip install --no-index --no-deps <本地安装包>` 安装。包版本为 `webrtcvad-wheels 2.0.14.post1`，Python 封装采用 MIT 许可，内置 WebRTC 代码采用 BSD 三条款许可。[PyPI 发布页](https://pypi.org/project/webrtcvad-wheels/2.0.14.post1/)
- 复用 Silero 指标文件中记录的 R02、R06 PCM WAV，并校验输入哈希。WebRTC 每条录音分别初始化模式 2，以 20 毫秒帧处理 16 kHz 单声道 PCM16，取相邻语音帧之间的间隙，门槛沿用 Silero 的 350 毫秒，不加边界填充。人工标注仅用于匹配重叠最大的检测结果。

~~~powershell
python -B .\experiments\pronunciation\compare_pauses.py --silero-metrics .\local\audio\pronunciation\pauses\20261204T082446069554Z\metrics.json --labels .\local\data\pronunciation\pause-boundaries.csv
~~~

- 运行输出 `local/audio/pronunciation/pauses/webrtc-20261204T085405247508Z/metrics.json`。WebRTC 在 350 毫秒门槛下两处均漏检。去掉门槛后，R02 与标注重叠最多的间隙为 4.460–4.600 秒，共 140 毫秒，起点晚 230 毫秒。R06 的标注区间内没有重叠的内部间隙。WebRTC 初始化和逐帧判定耗时约 0.77 毫秒和 0.81 毫秒，分别对应 R02 和 R06。Silero 检出两处，暂用于句间停顿提示。本次结果覆盖同一人的两处标注和一组 WebRTC 参数。
- 安装后在同一环境运行 `python -B -m pip check`，ASR 和 TTS 单元测试分别通过 19 项和 3 项。ASR 用 `benchmark.py --sample R06 --cpp-executable` 指定现有 b5907 CLI 复跑，输出 `local/audio/asr/runs/20261204T085257551536Z/`，两套转写和 WER 与安装前一致。TTS 用各引擎的 `benchmark.py <引擎> --quick` 复跑，两套各生成两份可解码 WAV，结果在 `local/audio/tts-benchmark/piper-20261204T085257940351Z/` 和 `local/audio/tts-benchmark/kokoro-20261204T085410579801Z/`。Kokoro 的沙箱调用因 eSpeak 临时 DLL 写入权限失败，改用本机执行并把临时目录指向项目缓存后通过。

## E005 · 2026-12-04 · 音素对齐初测

- 基线为 `388a8946a88bb879b60408b10942bc6169091673`。MFA 输入沿用 E003 的完整 R02 PCM WAV（10.0 秒，16 kHz 单声道 PCM16），其前 5 秒与 Audacity 标注副本的 PCM 逐字节相同。原音与按 R02 实际朗读内容填写的文本在 `local/audio/pronunciation/alignment/input/`，人工标注的第 3 词 `read` 和第 4 词 `after` 用于评估对齐结果。
- 在用户确认的 `local/models/pronunciation/mfa/` 保存官方 `english_us_arpa` v3.0.0 英语声学模型和发音词典。两项均采用 CC BY 4.0，下载校验发布页字节数并记录实测 SHA-256。模型为 `d35ce271ded357d833d2f4b8d1041dc3748b9538567ba13f2c697f4e4126711b`，词典为 `e8c6c7b036ae2b7c78d2768b8dc6b1f9359175b842956d00b48c53c9c332e6b0`。模型 ZIP 通过完整性检查，词典覆盖本条录音的 12 个不同词。[声学模型发布页](https://github.com/MontrealCorpusTools/mfa-models/releases/tag/acoustic-english_us_arpa-v3.0.0) · [词典发布页](https://github.com/MontrealCorpusTools/mfa-models/releases/tag/dictionary-english_us_arpa-v3.0.0)
- 首次安装使用锁定 Python 3.12.16 的 OpenBLAS 方案，Conda 在 Windows 的 `gdk-pixbuf` 安装后步骤报错并回滚。从本地 pip 缓存恢复回滚遗漏的 `typing-extensions 4.16.0`，`pip check` 通过。随后将 `gdk-pixbuf` 和 `librsvg` 统一为 conda-forge 来源重试。
- 重试在现有 `SpeakAI` 环境装入 MFA 3.3.7（MIT）、Kaldi 5.5.1172 CPU、Kalpy 0.10.6 和 OpenBLAS。Conda 使用 `--freeze-installed`，优先使用 conda-forge，并保留原 Python 构建与其包来源。安装仍打印部分图像加载器警告，`mfa version` 返回 3.3.7。用校验后的本地安装包补装 `seaborn 0.13.2`、`pandas 2.3.3` 和 `pytz 2026.6` 后，`pip check` 通过，逐项核对安装前已有的 Python 包版本均一致。[MFA 项目](https://github.com/MontrealCorpusTools/Montreal-Forced-Aligner/tree/v3.3.7)
- 首次使用完整词典，约 5 分钟仍未生成 TextGrid，随后结束该进程。改为从官方词典保留 R02 的 12 个不同词所对应的全部 22 条发音，声学模型和整条录音沿用原输入。关闭在线模型访问和额外分词，CPU 运行一个任务，OpenBLAS 和 OpenMP 各限一个线程。首次成功对齐耗时 11.987 秒，按下列命令复跑耗时 7.738 秒，均含 Conda 启动。产物在 `local/audio/pronunciation/alignment/mfa-20261204T093256906062Z/` 和 `local/audio/pronunciation/alignment/mfa-20261204T093445608194Z/`。[MFA 单文件对齐命令](https://montreal-forced-aligner.readthedocs.io/en/v3.3.7/user_guide/workflows/alignment.html)

在项目根目录激活 `SpeakAI` 后运行。出现 `R02.TextGrid` 和 `review/metrics.json` 表示对齐与回放均已保存。若跳过输入准备，先按本节第一条把 E003 的 R02 原 PCM 和对应朗读文本分别保存为 `R02.wav` 和 `R02.lab`。

~~~powershell
$inputDir = 'local/audio/pronunciation/alignment/input'
$modelDir = 'local/models/pronunciation/mfa'
$run = 'local/audio/pronunciation/alignment/mfa-' + (Get-Date).ToUniversalTime().ToString("yyyyMMdd'T'HHmmssffffff'Z'")
$env:MFA_ROOT_DIR = Join-Path $PWD.Path 'local/cache/mfa/runtime-single-recording'
$env:NUMBA_CACHE_DIR = Join-Path $PWD.Path 'local/cache/mfa/numba'
$env:HF_HUB_OFFLINE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
New-Item -ItemType Directory -Path $run
python -B .\experiments\pronunciation\prepare_mfa_dictionary.py "$inputDir/R02.lab" "$modelDir/english_us_arpa.dict" "$run/R02-english_us_arpa.dict"
mfa align_one "$inputDir/R02.wav" "$inputDir/R02.lab" "$run/R02-english_us_arpa.dict" "$modelDir/english_us_arpa.zip" "$run/R02.TextGrid" --no_tokenization --num_jobs 1
python -B .\experiments\pronunciation\review_phone_alignment.py "$inputDir/R02.wav" "$inputDir/R02.lab" "$run/R02.TextGrid" .\local\data\asr\R02-word-boundaries.csv "$run/review"
~~~

- `read` 的 MFA 词界为 2.13–2.62 秒，起点比人工早 110 毫秒、终点早 240 毫秒，音素序列为 `R IY1 D`。`after` 为 3.02–3.42 秒，起点与人工一致、终点早 40 毫秒，音素序列为 `AE1 F T ER0`。两次运行的目标词时间和音素区间一致。已按人工词界、MFA 词界和 MFA 音素区间分别导出片段并逐字节核对原音。当前人工参考覆盖整词，音素边界待标注，先回听两处 MFA 词尾。
- 依赖变更后，ASR 19 项和 TTS 3 项单元测试通过。两套 ASR 对 R02 的文字转写和 WER 与 E003 的 R02 运行一致，复跑结果在 `local/audio/asr/runs/20261204T093006634177Z/`。用 `benchmark.py <引擎> --quick` 复跑两套 TTS，各有两份可解码 WAV，产物在 `local/audio/tts-benchmark/piper-20261204T092943472193Z/` 和 `local/audio/tts-benchmark/kokoro-20261204T092945794008Z/`。
- 用户回听 MFA 词界切出的 R02 样例，确认 `read` 和 `after` 听感均完整。当前核听覆盖整词。下一步核对 `after` 的 `F` 区间 3.14–3.20 秒，按 `review/metrics.json` 从原始 PCM 切出整词和 60 毫秒音素片段。将整词放在前面，音素连续播放两次，每段之间插入 0.50 秒静音。产物 `review/R02-04-after-f-review.wav` 已逐字节核对音频采样，待用户判断片段中是否能听到摩擦声。
- 用户确认 R02 的 60 毫秒 `F` 片段能听到摩擦声。该次核听确认自动截片中有可听线索，人工音素起止时间待标注。
- 用同一 Windows `SpeakAI` 环境、MFA 模型、22 条词典发音和 `mfa align_one --no_tokenization --num_jobs 1` 设置，对齐 E003 的 R06 背景声原录音。输入 SHA-256 与 E004 一致，沿用相同朗读文本。MFA 估计 `after` 为 2.71–2.94 秒，其中 `F` 为 2.77–2.87 秒，共 100 毫秒。对齐耗时 14.679 秒，含 Conda 启动。TextGrid、指标和按 R02 同样方式制作的 `R06-after-f-review.wav` 保存在 `local/audio/pronunciation/alignment/mfa-r06-20261204T120022509430Z/`，待核听 R06 截片中的摩擦声。
- 用户确认在 R06 截片中也能听到 `after` 的 `/f/` 摩擦声。MFA 在 R02 和 R06 这两处提供了可核听的音素片段，人工音素起止时间及误报率待独立样例核对。

## E006 · 2026-12-04 · HuBERT 音素 CTC 初测

- 基线为 `388a8946a88bb879b60408b10942bc6169091673`。在 Windows `SpeakAI` 的现有 ONNX Runtime 1.32.0 上运行 HuBERT 动态 INT8 ONNX，设备为 `CPUExecutionProvider`，四个推理线程。用户确认存放到 `local/models/pronunciation/ctc/hubert-base-phoneme-en-onnx/`。模型为 Apache-2.0，导出版本 `f3bb2cd6e990ec859a9a2f7bb5e29d083893dd41`，SHA-256 为 `87d0debefeef6ebbc2b5e5bcdafeeebf171714c424abe517c66cedac198eba06`，配套词表和配置来自上游版本 `132c3327b3150dc081f14035e1d31adb6db5074a`。资产清单记录了各文件哈希。[ONNX 发布](https://huggingface.co/ron-jo/hubert-base-phoneme-en-onnx/tree/f3bb2cd6e990ec859a9a2f7bb5e29d083893dd41) · [上游音素模型与词表](https://huggingface.co/Peacockery/hubert-base-phoneme-en/tree/132c3327b3150dc081f14035e1d31adb6db5074a)
- 使用与 MFA 哈希相同的 R02、R06 完整 PCM 和相同朗读文本。复用 E005 词典的发音，去掉重音数字后取各词的最高权重读法。`usually read` 中的 `read` 固定为现在时的 `R IY D`。直接对完整 16 kHz PCM 做整条零均值、单位方差归一化。模型输出 43 个类别，空白 ID 为 40。按 20 毫秒帧步长和 25 毫秒卷积感受野，将 CTC 路径上的非空白帧换算回原音时间。MFA 区间用于对齐后的比较。用穷举验证 40 个可达的短路径，并验证无效路径会报错。

~~~powershell
python -B .\experiments\pronunciation\compare_phone_ctc.py --model-dir .\local\models\pronunciation\ctc\hubert-base-phoneme-en-onnx --transcript .\local\audio\pronunciation\alignment\input\R02.lab --dictionary .\local\audio\pronunciation\alignment\mfa-20261204T093445608194Z\R02-english_us_arpa.dict .\local\audio\asr\runs\20261203T161208128593Z\R02.wav .\local\audio\asr\runs\20261204T074730058473Z\R06.wav
~~~

- 结果在 `local/audio/pronunciation/alignment/ctc-20261204T120819142896Z/`。加载耗时 0.2301 秒，R02 推理与路径搜索分别为 0.2521 秒、0.0083 秒，R06 分别为 0.2432 秒、0.0069 秒。

| 录音 | MFA 已核听 `/f/` 区间 | CTC 约束 `F` 帧 | 该帧最高概率类别 |
| --- | --- | --- | --- |
| R02 | 3.140–3.200 秒 | 3.1625–3.1825 秒 | `V`，0.53317 |
| R06 | 2.770–2.870 秒 | 2.7825–2.8025 秒 | `V`，0.64604 |

- 两个 CTC 候选帧均落在已核听的 MFA 区间内。该帧 `F` 的概率在 R02 为 0.3458，在 R06 为 0.02155。对整段 MFA 区间检查帧中心，最高类别为 `V` 或空白。已导出两个回放，顺序为整词、MFA 截片、CTC 截片，每段之间留 0.50 秒静音，并核对原始采样。每个 CTC `F` 帧只覆盖 20 毫秒。两条 `read` 的约束 `D` 帧中，最高类别也均为 `T`。
- 另用现有 Piper `en_US-ljspeech-medium` 各合成一次 `fan` 和 `van`，经 ASR 实验同一重采样入口归一成 16 kHz PCM，再做无约束贪心解码。输出分别为 `EH N` 和 `DH EH N`，词首 `F`、`V` 各自均未命中。原音及数据在本轮的 `synthetic-control/`，与真人样本分别记录。下一步用独立真人 `fan` 和 `van` 样本核对这两个辅音的区分。

### R07 真人 `fan` 和 `van` 对照

- 从用户提供的 R07 录音复制原件到 `local/audio/pronunciation/alignment/r07-20261204T121906690885Z/`，核对原件哈希后通过 ASR 的 `normalize` 解码成 5.10 秒的 16 kHz 单声道 PCM16。基线为 `388a8946a88bb879b60408b10942bc6169091673`，两套方法读取同一份 `R07.wav`，SHA-256 为 `53a652cd746d273d5be4c96c5c7bc31fa875fc57591d82ff02c7bfb78f504f0f`。预设文本为 `I said fan. I said van.`，从官方词典为 4 个不同词保留 5 条发音。
- 沿用 E005 的 `mfa align_one --no_tokenization --num_jobs 1` 和 E006 的 `compare_phone_ctc.py`。两条命令均使用该目录的 `R07.wav`、`R07.lab` 和 `R07-english_us_arpa.dict`，模型与 CPU 配置沿用前轮。MFA 生成 `R07.TextGrid`，含 Conda 启动耗时 10.177 秒。CTC 加载、推理和路径搜索分别耗时 0.1977、0.1047、0.0035 秒，保存于 `ctc-20261204T121927185713Z/`。

| 目标词 | MFA 自动词首区间 | CTC 约束候选帧 | 候选帧最高概率类别 |
| --- | --- | --- | --- |
| `fan` | `F`，1.980–2.180 秒 | 2.0025–2.0425 秒 | 两帧均为 `F` |
| `van` | `V`，3.540–3.570 秒 | 3.7625–3.7825 秒 | `W` |

- 在整个 MFA 词区间内，CTC 的无约束解码在 `fan` 检出 `F EH`，在 `van` 检出 `W EH`。`fan` 的 `F` 峰值后验为 0.98442。`van` 区间的 `V` 与 `W` 峰值后验分别为 0.00147 和 0.93850。两种方法在 `fan` 的词首位置有重叠，`van` 的词首位置相差约 0.2 秒。真人核听与人工音素起止标注待补。
- `R07-fan-van-review.wav` 依次播放两个整词。`R07-van-onset-review.wav` 播放整词后，将覆盖两种候选位置的 3.490–3.863 秒原音播两遍。两份回放均按样本核对，位置与标签保存在 `fan-van-comparison.json`。先核听第二个词的开头。
- 用户在上一版回放中听到摩擦声，也听到 `said` 的尾音 `/d/`。上一版词首从 3.490 秒开始，覆盖 MFA 标出的 `/d/` 区间 3.510–3.540 秒。已生成 `R07-van-word-start-review.wav`，先播放 3.540–4.120 秒的整词，再将从 `van` 估计起点开始的 3.540–3.8625 秒原音播两遍。采样与原录音一致，待复听缩短的片段是否仍能听到摩擦声。
- 用户确认新版的摩擦声清楚，并补充自己拖长了 `said` 的元音。MFA 估计两处 `said` 的 `EH1` 分别为 1.590–1.830 和 3.290–3.510 秒。该时间为模型输出，用户确认的是听感。
- 沿用 `compare_phone_ctc.py`，给 `fan` 和 `van` 各准备两种仅保留原词 PCM 的输入。一种直接切出词区间，一种保持原录音长度及词的原始位置，将词外采样置零。两种输入都按模型原流程各自归一化。脚本以对应单词为文本并沿用 R07 的官方发音子集，四份输入的词内采样已与原音核对。

| 输入范围 | `fan` 约束词首帧的最高类别 | `van` 约束词首帧的最高类别 |
| --- | --- | --- |
| 完整原录音 | `F` | `W` |
| 单词截片 | 空白 | 空白 |
| 保留原时间轴，词外置零 | `S` | `DH` |

- 结果及换算到原录音的候选帧位置在 R07 目录的 `word-context-check/comparison.json`，运行明细在其 `fan/` 和 `van/` 子目录。改变输入范围时，两个词的 HuBERT 候选类别均随之改变。当前证据支持 R07 的摩擦声可回听，元音拖长因素需单独控制后验证。下一步从未经裁剪的 `R07.wav` 标注第二个词开头的摩擦声起止时间。
- 用户在 Audacity 给出 3.680–4.130 秒的选区，持续 450 毫秒，保存在 `local/data/pronunciation/phone-boundary-reviews.csv`。HuBERT 的候选帧 3.7625–3.7825 秒落在选区内，最高概率类别为 `W`。MFA 的 `V` 区间在选区前 110 毫秒结束，选区终点比 MFA 整词终点晚 10 毫秒。已导出 `R07-van-user-selection-review.wav`，按原音采样逐字节核对。当前标注状态为候选选区，待回听末尾是否带入后续元音。
- 用户随后给出 3.680–5.100 秒，和原录音终点对齐。新增的 4.130–5.100 秒均方根电平约 –33.9 dBFS，前一段 3.680–4.130 秒约 –12.2 dBFS。保留两次选区记录，将先前较短的区间在 3.800 秒处拆成 A（3.680–3.800 秒）和 B（3.800–4.130 秒）辅助核听。分割点参考该处的局部电平变化。两份回放 `R07-van-listen-A.wav` 和 `R07-van-listen-B.wav` 的音频采样已与原录音核对，摩擦声边界待确认。
- 用户修订 R07 的 `van` 词首选区为 **3.680–3.870 秒**，长 190 毫秒，作为本轮人工参考单独写入 `local/data/pronunciation/phone-boundary-reviews.csv`。MFA 的 `V` 区间 3.540–3.570 秒起点早 140 毫秒，终点早 300 毫秒，两个区间相隔 110 毫秒。HuBERT CTC 的 20 毫秒候选帧 3.7625–3.7825 秒完全落在选区内，该帧最高概率类别为 `W`。定位重叠和标签一致性分别记录。
- 复核原音哈希、时间差和截出的 3,040 个 PCM 采样。回放为 R07 目录的 `R07-van-manual-boundary-review.wav`，首尾各有 0.50 秒静音。R07 保留为词首位置和音素标签的复核样例。

## E007 · 2026-12-04 · 文章库环境预检

- E002–E006 已覆盖本机示范、漏读回放、停顿和音素解释的基础可行性。首版示范采用 Kokoro ONNX，疑似漏词沿用 faster-whisper 的转写和词位对齐，句间停顿采用 Silero VAD。音素深化验收保留 R02、R06 和 R07 原音、人工区间与反例。
- 基线为 `388a8946a88bb879b60408b10942bc6169091673`，环境为 Windows 11 22631 和 `SpeakAI` Python 3.12.16。按用户确认把文章库安装包放在 `local/cache/app/wheels/`，先用 pip 预演确认只新增依赖，下载后根据 `resolved-wheels.json` 校验 SHA-256，通过 `python -B -m pip install --no-index --no-deps` 从本地安装。主要新增 FastAPI 0.165.1、Uvicorn 0.55.0、Pydantic 2.14.4 和 python-multipart 0.0.34。原有 Python 包版本逐项核对一致。[FastAPI 发布](https://pypi.org/project/fastapi/0.165.1/) · [Uvicorn 发布](https://pypi.org/project/uvicorn/0.55.0/) · [TXT 上传依赖](https://pypi.org/project/python-multipart/0.0.34/)
- 在系统回环地址用临时 Uvicorn 服务核对 HTTP。SQLite 3.54.1 查询返回 200，带 UTF-8 BOM 的两句验收 TXT 通过 multipart 上传，响应正文与预期一致。应用端的文章版本持久化是下一项验收。
- `pip check` 通过，ASR 19 项和 TTS 3 项单元测试通过。R02 的两套 ASR 重跑后转写及 WER 一致，结果在 `local/audio/asr/runs/20261204T125903892422Z/`。Kokoro 和 Piper 各生成两份可解码 WAV，目录分别是 `kokoro-20261204T125911243778Z/` 和 `piper-20261204T125908930783Z/`。Silero 与 WebRTC 在 R02、R06 上的停顿结果与原实验一致，R07 的 MFA TextGrid 哈希及 HuBERT 候选帧和后验也一致。
- 下一阶段以粘贴和 TXT 导入、文章版本保存、重启后读回新旧版本为验收。文件清单、接口和验证命令见 [文章库后端实施计划](superpowers/plans/2026-12-04-article-library.md)。

## E008 · 2026-12-04 · 文章库后端与重启验收

- 从 GitHub 的 `main` 核对基线 `388a8946a88bb879b60408b10942bc6169091673`。在独立工作树的 `codex/article-library` 分支实现文章库后端，原实验工作区的改动保留。
- 本机入口为 `scripts/start-local.ps1`。FastAPI 提供 TXT 导入预览、粘贴正文保存、追加版本、列表和新旧版本查询。SQLite 保存正文哈希、不可变版本与段句词的字符区间。数据库默认位于 `local/db/speakai.sqlite3`，可用 `SPEAKAI_DB_PATH` 指定验收数据库。
- 用 Windows PowerShell 启动入口和测试数据库运行两句样例。UTF-8 BOM TXT 上传返回 200。保存 `class` 原文得到文章 1 的第 1 版，改为 `school` 后得到第 2 版。停止服务并以同一数据库重启，两版均返回 200，版本号、正文和位置与保存时的响应一致。实际请求所用命令和结果保存在 `local/cache/app/article-e2e-20261204T132752520916Z/acceptance.json`。
- 存储和 HTTP 测试在实现前分别因缺少模块而失败。实现后通过，复查又发现句末的 `p.m.` 合并下一句话。加入复现测试并修复后，`python -B -m unittest discover -s tests -p 'test_article*.py'` 9 项通过，ASR 19 项、TTS 3 项及 `pip check` 通过。核对了暂存差异和本机数据忽略规则。
- 本地 Git 作者身份缺失，提交命令报错。文章库的 9 个文件已在该独立分支暂存。

## E009 · 2026-12-05 · 文章库人工复核

- 用户在 Windows PowerShell 执行 `git fetch origin codex/article-library`，再用 `git switch --detach 42988825776615ecf6d1772c0ad22aca20b0766c` 检出 PR 对应提交。`git rev-parse --short HEAD` 返回 `4298882`。检出时终端显示保留 `AGENTS.md` 和 `README.md` 的已有改动。[文章库 PR #3](https://github.com/bxcmars/SpeakAI/pull/3)
- 在 `SpeakAI` Conda 环境运行 `.\scripts\start-local.ps1`，Uvicorn 在 `http://127.0.0.1:8765` 启动。`Invoke-RestMethod 'http://127.0.0.1:8765/api/health'` 返回 `status = ok`，服务端日志为 `200 OK`。
- 使用 `curl.exe -fsS -F 'file=@D:/review.txt'` 向 `/api/imports` 上传两句验收短文，预览返回完整正文。用 `POST /api/articles` 保存为 `Reading`，再通过 `POST /api/articles/{id}/versions` 将 `class` 改为 `school`。直接查询文章返回第 2 版，显示 `after school`。传入首版的 `version_id` 后返回第 1 版，显示 `after class`。
- 三张原图归档在 `local/evidence/`，依次为 `E009-01-article-commit-health.png`、`E009-02-article-windows-start.png`、`E009-03-article-import-versions.png`。归档副本的 SHA-256 与原图一致。人工重启后的再次查询和第二台 Windows 的部署结果待补记录。本机脚本重启验收见 E008。

## E010 · 2026-12-05 · 本机按句示范音

- 文章库 [PR #3](https://github.com/bxcmars/SpeakAI/pull/3) 已合并。从 `origin/main` 的 `f8a377d118dce56eac5dcf28d41c9a3e7ecd7160` 切出短分支 `codex/sentence-demo`，保留已有实验和文档改动。阶段验收提交为 `3514895f03e845fd4f3d47ade103e01e5e6fa120`。[按句示范 PR #4](https://github.com/bxcmars/SpeakAI/pull/4)
- 实测 Windows 11 22631、`SpeakAI` Python 3.12.16、Kokoro ONNX 0.6.1、ONNX Runtime 1.32.0、phonemizer 3.6.0、espeakng-loader 0.2.4。CPU 合成使用 `af_heart`、`en-us`、`1.0×`。既有 Kokoro `model-files-v1.1` 发布资产 `kokoro-v1.0.onnx` 和 `voices-v1.0.bin` 的 SHA-256 与本地清单一致。上游 Kokoro-82M 模型卡记录 Apache-2.0，音色随发布资产提供。[模型来源与许可](../experiments/tts/assets.json)
- 从 `scripts/start-local.ps1 -Port <本机空闲端口>` 启动，向 `/api/imports` 上传带 UTF-8 BOM 的两句验收样例，保存后以文章、版本和句子 ID 请求首句。原版输出 `2.357` 秒、24 kHz、16-bit 单声道 PCM WAV，首次请求 `1.984` 秒、重复 `0.016` 秒，字节分段返回 HTTP `206`。将 `class` 改为 `school` 后生成 `2.265` 秒的新版首句。同库重启后两版分别返回各自的正文和 WAV，哈希与缓存修改时间均和各自重启前一致。两次独立冷合成的时长一致，PCM 哈希不同。
- 回归命令为 `python -B -m unittest discover -s tests`（14 项）、`python -B -m unittest discover -s experiments/asr -p test_benchmark.py`（19 项）和 `python -B -m unittest discover -s experiments/tts -p test_benchmark.py`（3 项）。`pip check`、`git diff --check`、暂存差异和 README 的 `git check-ignore` 均通过。审查时复现了运行中替换模型文件可能复用旧指纹，修复后补测相同服务实例和重启后的缓存选择。
- 状态、输出和用时在 `local/cache/app/sentence-demo-20261204T171300117075Z/acceptance.json`。可用 `python -B local/cache/app/verify-sentence-demo.py (Get-Process -Id $PID).Path` 重跑。同一批样音在 `local/audio/sentence-demo-acceptance-20261204T171300117075Z/`。[播放步骤](../server/README.md#按句播放示范音)
- 用户在同一聊天核听首句示范后反馈「通过」。本次记录为首句示范人工核听通过，第二台 Windows 部署待测。

## E011 · 2026-12-05 · 首读录音与疑似漏读回放

- `codex/first-reading` 基于示范音提交 `3514895f03e845fd4f3d47ade103e01e5e6fa120`，验收提交 `7c1fbefd48f7218577868490c2d7ff995f9daaad`。示范音 PR #4 仍在复核，本轮 PR 以示范音分支为比较基线。[首读 PR #5](https://github.com/bxcmars/SpeakAI/pull/5)
- Windows 11 22631，`SpeakAI` Python 3.12.16，PyAV 19.0.2 解码，faster-whisper 1.2.1、CTranslate2 4.9.1、Systran `base.en` 的既有 MIT 权重。CPU `float32`、4 线程、beam 5、英语、启用词级时间。模型哈希与 E003 使用的文件一致。原录音按容器保存，转写和完整回放使用同一条 16 kHz 单声道 PCM 时间轴。[ASR 实验指南](../experiments/asr/README.md)
- 运行 `python -B local/cache/app/verify-first-reading.py (Get-Process -Id $PID).Path`。脚本通过 `scripts/start-local.ps1 -Port <本机空闲端口>` 启动服务，将 README 两句短文存为第 1 版，提交已有真人录音 R02、R06、R01，再把 `class` 改成 `school` 并重启。三个报告均仍属于第 1 版，完整录音可回放，保存的 M4A 与原输入逐字节一致。
- R02 和 R06 均提示 `aloud` 疑似漏读，原文偏移 `[15, 20)`。回放范围分别为 `1.68–4.00` 秒和 `1.60–4.18` 秒，均逐采样对照完整 PCM。R02 首读请求 `1.281` 秒，包含模型加载，后续 R06 与 R01 为 `0.578`、`0.609` 秒。R01 确实朗读了 `aloud`，模型仍将该段识别成 `a lot`，本轮没有产生 `aloud` 漏读提示。
- 实测补齐了省略整句时的跨句回放、带重音符号的词位映射，以及读取 multipart 时的上传大小上限。`python -B -m unittest discover -s tests` 20 项通过，ASR 19 项和 TTS 3 项通过，`pip check` 与 Git 检查通过。本机合成的 WebM 和 Ogg 两个容器各成功解码为 1 秒 PCM，与真人录音验证分开记录。
- 完整转写、秒数和状态见 `local/cache/app/first-reading-20261204T172650948815Z/acceptance.json`。两条核听片段见 `local/audio/first-reading-review-20261204T172650948815Z/`。浏览器麦克风交互及第二台 Windows 待验收。[Windows 操作步骤](../server/README.md#上传首读并回听疑似漏词)
- 用户回听本轮 R02、R06 两段后反馈「完整」。记录为相邻词 `read after` 回放核听通过。

## E012 · 2026-12-05 · 按句重练与首读对照

- 重练分支基于首读 `7c1fbefd48f7218577868490c2d7ff995f9daaad`，验收提交 `90120dd57e0e2f4b1c40b83f3a33f32617e460dc`。现有首读数据库的旧录音和报告继续可读。重练生成新 ID，关联原首读并沿用原文章版本。[重练 PR #6](https://github.com/bxcmars/SpeakAI/pull/6)
- 用 `python -B local/cache/app/verify-sentence-retry.py (Get-Process -Id $PID).Path` 在 Windows 11 22631、`SpeakAI` Python 3.12.16 下从 `scripts/start-local.ps1` 启动。提交 R02 整篇首读，将文章 `class` 改为 `school` 后，对原版第一句提交两次重练。一次使用 R01 既有真人录音 `0–4.45` 秒片段，一次使用当次 Kokoro 合成的同一句。模型沿用 E010、E011 的本机配置。重启后列表仍返回两条独立重练，首读、重练和漏读片段 WAV 均与各自重启前逐字节一致。
- R02 首次请求约 `1.391` 秒。R01 真人片段重练约 `0.735` 秒，转写为 `I usually read a lot of the class`，`aloud` 的对照状态为 `unconfirmed`。Kokoro 合成对照约 `0.547` 秒，成功匹配 `aloud`，词时间为 `0.82–1.12` 秒。真人与合成结果分别记录。
- 21 项应用测试、19 项 ASR 测试、3 项 TTS 测试通过。`pip check`、Git 状态、差异检查及本机数据忽略规则均已核对。另用旧首读版代码生成测试数据库，再验证升级后可关联和回放原首读。
- 完整报告见 `local/cache/app/sentence-retry-20261204T173836166971Z/acceptance.json`。回放样本见 `local/audio/sentence-retry-review-20261204T173836166971Z/`。用户新录的真人单句见 E013。[重读步骤](../server/README.md#重读原文句段并对照首读)

## E013 · 2026-12-05 · 真人单句重练复核

- 本次将用户新录的 M4A 编号为 R08。原件 `57,826` 字节，保存副本与原件的 SHA-256 一致。使用 `python -B local/cache/app/verify-recorded-retry.py <录音路径> (Get-Process -Id $PID).Path` 经 Windows 启动脚本提交到 E012 已保存的 R02 首读。目标仍是文章第 1 版第一句 `I usually read aloud after class.`。验收提交为 `90120dd57e0e2f4b1c40b83f3a33f32617e460dc`。
- R08 得到独立的重练 ID。16 kHz、16-bit 单声道 PCM 长 `6.500` 秒，提交及处理 `1.234` 秒。关闭并重新启动服务后，R02 首读、R08 报告及两轮完整录音都能查询，R02 的漏读片段也仍可回放。所有回放字节与重启前一致。
- 同一份 R08 PCM 分别跑 faster-whisper 1.2.1 与 whisper.cpp b5907，设置及权重沿用 E003、E011。faster-whisper 的转写是 `I usually read a lot of the cuts.`，应用对 `aloud` 返回 `unconfirmed`，该词没有匹配时间。whisper.cpp 的转写为 `I usually read a lot of the cops`，耗时约 `0.936` 秒。两套结果均保留为 ASR 核听样例。
- 完整报告、第二套引擎的命令和时间戳分别在 `local/cache/app/recorded-retry-20261204T175239922752Z/acceptance.json` 和同目录的 `engine-crosscheck.json`。人工试听用的 `local/audio/recorded-retry-review-20261204T175239922752Z/R08-reading.wav` 与服务回放逐字节一致。
- 用户回听 R08 后确认 `read` 后的 `aloud after class`「完整清楚」。本次核听确认 R08 读出了目标短语，应用的「未确认」结果保留。将 R02 的真实漏读和 R08 的 ASR 误识别配对保存，用于后续回归时核对两类情况。

## E014 · 2026-12-05 · 浏览器录音与重启回放

- 验收提交 `e9cfa3d935f999d4374c08251f172ce893cb8f8b`，基于重练提交 `90120dd57e0e2f4b1c40b83f3a33f32617e460dc`。Windows 11 22631，`SpeakAI` Python 3.12.16，Node 24.16.0，Edge 158.0.4370.45。验收页由 FastAPI 同源提供。首读和重练复用既有本机模型。正式网页视觉待用户模板。[浏览器录音 PR #7](https://github.com/bxcmars/SpeakAI/pull/7)
- 通过 `node tests/verify_browser_recording.mjs <PowerShell 路径> <Edge 路径> <R02 WAV 路径> <R08 WAV 路径>` 调用 `scripts/start-local.ps1`。用已有真人音频模拟麦克风输入。通过网页保存并打开文章，播放示范，再暂停、继续和停止录音。停止后在浏览器试听，确认提交后写入 SQLite 和本机音频目录。Edge 实际提交的容器为 WebM/Opus。
- R02 拟真首读标出 `aloud` 疑似漏读，回放区间 `1.68–4.42` 秒，邻词为 `read after`。从该提示重练时，示范和评测均锁定为同一个句子。R08 拟真重练转写成 `I usually read a lot of the class`，报告仍将 `aloud` 标为未确认。重启服务和浏览器后，重新打开首读地址，完整首读、相邻原音和重练三段均可播放。
- 命令 `node --test --test-isolation=none tests/test_browser_recording.mjs` 通过 3 项。Python 应用 21 项、ASR 19 项、TTS 3 项、`pip check` 及 Git 检查均通过。端到端结果在 `local/cache/app/browser-recording-1796407542319/acceptance.json`。验收页已在本机 `127.0.0.1:8765/recording-check/` 启动，真实麦克风授权和录音待用户操作。[浏览器录音步骤](../server/README.md#浏览器录音验收)

## E015 · 2026-12-05 · 按标点重读完整句段

- 用户以录音验收页截图说明重读目标改为所在的完整句段，按标点确定范围。新范围沿用原版字符偏移，中英文标点可分段，保留词内撇号、连字符和小数点。词级提示可继续回放，直接选句和从词提示进入都会显示并评测完整句段。
- 验收提交 `73a26846735293cf8c2c6481f0abf461954ac51e`，Edge 158.0.4370.45 从 `scripts/start-local.ps1` 启动的验收页运行 `node tests/verify_browser_recording.mjs <PowerShell> <Edge> <R02 WAV> <R08 WAV>`。直接选择第二段时目标为 `It helps me notice the words I miss.`。点 `aloud` 提示的重读入口后，目标和示范切到逗号前的 `I usually read aloud after class,`，字符区间 `[0, 33)`。重启后原首读、相邻片段和重读均能播放。[按标点重读 PR #8](https://github.com/bxcmars/SpeakAI/pull/8)
- 应用 23 项、ASR 19 项、TTS 3 项、浏览器录音模块 3 项通过。验证了无空格句号、相邻引号和词内不换行连字符。`pip check`、Git 差异及本机数据忽略规则通过。Edge 端到端记录在 `local/cache/app/browser-recording-1796411842122/acceptance.json`。
- 更新本机服务后重新打开用户已有首读。该报告没有疑似漏读提示，网页仍启用了「重读所选句子」。原报告和 WAV 在更新前后逐字节一致。服务复核记录在 `local/cache/app/punctuation-live-20261204T191730317Z/running.json`。
- 真实浏览器首读复核已确认录音通过页面提交并可从服务播放。保存的 WAV 为 `42.540` 秒、16 kHz、16-bit 单声道，当前报告没有疑似漏读提示，转写与目标短文存在多处差异。沿用该首读继续真实麦克风验收，待在网页选第一句完整重读，检查新报告与两轮回放。复核提交为 `73a26846735293cf8c2c6481f0abf461954ac51e`。

## E016 · 2026-12-05 · 浏览器真人重读关联纠正与采集复核

- 用户确认最新截图中的 `31.320` 秒录音为第三次正式重读，前两次为试音，不纳入本次验收。服务日志显示截图对应的录音走了 `POST /api/attempts`，保存为整篇首读。经原首读的按句重读接口提交同一容器，补建关联记录，目标为原版第一句 `I usually read aloud after class.`。原首读、截图记录和两条试音都保留。补建记录的原容器和回放 WAV 分别与截图录音逐字节一致。保存及复核提交为 `73a26846735293cf8c2c6481f0abf461954ac51e`。
- 整段 PCM 均方根约 `−41.5 dBFS`。沿用 E005 的 Silero VAD 配置，检测到 `15.616–18.848` 秒共 `3.232` 秒语音候选。取两端各加 `0.350` 秒的原声 `15.266–19.198`，均方根约 `−37.6 dBFS`，分别跑既有 faster-whisper 和 whisper.cpp。两套转写均偏离目标句，`aloud` 的转写验收待补。关联和播放已复核，原件与截片只保存在 `local/`。
- 执行 `python -B local/cache/app/recover-browser-retry.py` 的结果在 `local/cache/app/browser-retry-recovery-20261205T035701540584Z/recovery.json` 和 `excerpt-check.json`，对应 WAV 在 `local/audio/browser-retry-recovery-20261205T035701540584Z/`。分辨截图与试音时的输入检查在 `local/cache/app/live-mic-review-20261204T194847260246Z/acceptance.json`。
- 使用真实首读链接复现刷新后回到整篇首读。修复提交 `05eee456e39383f43358691c29189a0b18bff44d` 将所选句段与保存反馈绑定到重读模式。在真实首读链接上复查，页面恢复第一句并列出补建的录音。Edge 模拟麦克风回归通过，重启后仍恢复重读目标，原首读、漏读片段和重读均可播放。验收输出见 `local/cache/app/browser-recording-1796443285001/acceptance.json`。[PR #8](https://github.com/bxcmars/SpeakAI/pull/8)
- 用户人工确认重读原声能听清，判定录音与回放验收通过。该记录的两套引擎转写仍作为 ASR 偏差样例保留。

## E017 · 2026-12-05 · 停顿报告与原声回放

- 验收提交 `206d07201197ff338aa61cf8179f5e8422bcbde7`。Windows 11 22631、`SpeakAI` Python 3.12.16 和 ONNX Runtime 1.32.0 CPU。沿用 faster-whisper 1.2.1 自带的 Silero VAD v6 ONNX，模型 SHA-256 为 `4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2`。配置沿用 E004，检测阈值 `0.50`、结束阈值 `0.35`、最短语音 `120` 毫秒、最短停顿 `350` 毫秒、语音检测边界填充 `0`。Silero 上游采用 MIT 许可。[faster-whisper VAD 实现](https://github.com/SYSTRAN/faster-whisper/blob/v1.2.1/faster_whisper/vad.py) · [Silero VAD 许可](https://github.com/snakers4/silero-vad/blob/master/LICENSE)
- 从 `scripts/start-local.ps1` 启动，实际执行 `python -B tests/verify_pause_feedback.py (Get-Process -Id $PID).Path <Edge 路径>` 提交真人 R02 和 R06。R02 的句间停顿为 `4.224–4.608` 秒，持续 `0.384` 秒，相对人工起止误差为 `−6/+18` 毫秒。R06 为 `3.744–4.224` 秒，持续 `0.480` 秒，相对人工起止误差为 `+34/+44` 毫秒。首读完整请求分别用时 `1.906`、`0.687` 秒，包含转写和停顿分析。
- 句间定位要求最近的两侧转写词都与相邻两句的原文词匹配，词时间距对应停顿端点限在 `0.60` 秒内。复查发现默认 `0.35` 秒回放余量可能落在 R02 的 ASR `class` 估计词界之后。修复后可扩到匹配词的临近部分。两处实际回放为 `3.580–4.958` 秒及 `3.280–4.574` 秒，确认为原录音对应 PCM 样本，重启前后回放相同，Edge 158.0.4370.45 显示了两处时间和播放器。
- 应用 28 项、ASR 19 项、TTS 3 项、Node 3 项与 `pip check` 通过，Git 差异和本机数据忽略规则通过。历史用户报告经本机服务更新后可读取。最终复核结果在 `local/cache/app/pause-feedback-20261205T043118163060Z/acceptance.json`，试听在 `local/audio/pause-feedback-review-20261205T043118163060Z/`。[停顿反馈 PR #9](https://github.com/bxcmars/SpeakAI/pull/9)
- 用户回听 R02 和 R06 两段句间停顿原声后确认「能听到」。

## E018 · 2026-12-05 · 词级同步与原声回放

- 提交 `964323ac0327d249603880780e43836c0f547dab`，基于停顿阶段 `206d07201197ff338aa61cf8179f5e8422bcbde7`。继续使用现有 faster-whisper `base.en` 本机模型和 16 kHz 单声道 PCM。报告保留原版字符位置。只有所有最优文本对齐都指向同一识别词且时间可用时才提供高亮。点词回放各留最多 `0.60` 秒，重读仍使用标点确定的完整句段。[草稿 PR #10](https://github.com/bxcmars/SpeakAI/pull/10)
- Windows 11 和 Edge `158.0.4370.45` 从正常启动入口运行 `node tests/verify_browser_recording.mjs <PowerShell> <Edge> <R02 WAV> <R08 WAV>`。模拟麦克风使用已有真人录音，验证首读和重读后的原文高亮、播放中跳转、切换不同录音时单轨播放、重启恢复。R02 的 `read` 片段长度为 `1.90` 秒，PCM 与完整录音中的对应区间逐样本一致。R08 的 `aloud` 仍转写为 `a lot`，报告保持未确认。最终记录在 `local/cache/app/browser-recording-1796449004535/acceptance.json`。
- 执行 `python -B local/cache/app/verify-word-playback-raw.py (Get-Process -Id $PID).Path` 直接提交 R02 和 R06 的原 M4A，各产生 11 和 13 处同步位置，完整请求用时 `1.688` 和 `0.672` 秒。R02 的 `read` 自动起止误差为 `−560/−460` 毫秒，`after` 为 `−620/−220` 毫秒。原声片段 `1.08–3.00` 秒和 `1.80–3.84` 秒均覆盖相应的整段人工词界，并核对了重启前后的音频。记录在 `local/cache/app/word-playback-raw-20261205T053807818205Z/acceptance.json`。人工词界只比对了 R02 的两个词。
- 应用 32 项、ASR 19 项、TTS 3 项、Node 3 项、`pip check`、Git 差异和忽略检查通过。服务已更新。原首读和第三次正式重读仍可查询，接口返回的 WAV 哈希与保存在本机的文件一致。Edge 打开历史链接恢复了原来的重读句段，两条指定录音都有播放器。运行记录见 `local/cache/app/word-live-20261205T053652299Z/`。同学电脑部署复现和本阶段用户核听待实测。
- 用户要求跳过本阶段人工核听，继续下一项。原有自动验收结果保留。

## E019 · 2026-12-05 · 音素证据及静音反例复核

- 基线 `964323ac0327d249603880780e43836c0f547dab`，阶段提交 `af8c127b26872439b178d7b33aa9468e148ba503`。在 Windows 11 22631 的 `SpeakAI` Python 3.12.16 中运行 `python -B experiments/pronunciation/verify_phone_evidence.py local/data/pronunciation/phone-evidence-cases.json`。沿用 MFA 3.3.7、praatio 6.2.2、英语 `english_us_arpa` 声学模型和词典 v3.0.0，以及 HuBERT INT8、ONNX Runtime 1.32.0 CPU、NumPy 2.5.5。权重、词典和 HuBERT 词表的哈希与 E005、E006 清单一致。[复跑说明](../experiments/pronunciation/README.md)
- 用 R02、R06 的 `after` 与 R07 的 `fan`、`van` 比较完整 PCM、所在整句和参考区间置零的完整 PCM。R02、R06 的参考是已核听的 MFA 截片，R07 的 `fan` 是此前的 MFA 估计，`van` 用人工 `3.680–3.870` 秒选区。置零保留前后语音，输入仍使用原转录。
- 完整录音与整句条件下，四处 HuBERT 候选帧在原时间轴上的位置和最高类别一致。MFA 在三处返回相同区间。R07 的 `van` 为 `3.540–3.570` 秒和 `3.650–3.800` 秒，整句条件与人工区间重叠 120 毫秒。HuBERT 的两条 `3.7625–3.7825` 秒候选最高类别均为 `W`。
- R02 的 `3.140–3.200` 秒置零后，HuBERT 仍在 `3.1625–3.1825` 秒给出最高类别 `F`，对应的 320 个输入采样全为零。R06 候选在相同位置变为空白，R07 `van` 变成选区之前的 `D`。这些用例说明位置和标签需分别验证。现有样本用于回归，独立真人样本的误报率待测。
- 首次复跑复用了 MFA 按词典文件名生成的词表缓存，导致 R07 出现未知词。为每次运行单独设置 MFA 缓存，并为每条录音使用不同词典文件名后，四处完整录音、整句和置零条件均可比较。逐采样验证了 12 个条件的报告及 24 个原录音片段，人工词界和本机文件均保存在 `local/`。4 项音素测试、32 项应用测试、19 项 ASR 测试、3 项 TTS 测试、3 项 Node 测试、`pip check` 及 Git 忽略项和差异检查通过。
- 最终提交复跑的 MFA 单次命令用时约 `5.34–5.98` 秒，HuBERT 单次推理约 `0.05–0.23` 秒。原始报告和逐采样检查在 `local/audio/pronunciation/alignment/phone-evidence-20261205T055547056538Z/`。[草稿 PR #11](https://github.com/bxcmars/SpeakAI/pull/11)

## E020 · 2026-12-05 · 文章文件导入与校对

- 基线 `af8c127b26872439b178d7b33aa9468e148ba503`，阶段提交 `3266d5ab5a62fde71eefc7cc37ce09d2fbd513cc`。现有录音验收页支持 UTF-8 TXT、DOCX 和文本型 PDF。预览填入标题与正文，显式保存才写入文章库。取消导入恢复原编辑内容、首读和重读。[浏览器操作](../server/README.md#导入文件并校对) · [草稿 PR #12](https://github.com/bxcmars/SpeakAI/pull/12)
- 用户确认安装包放在 `D:/Homework/SpeakAI/local/cache/wheels`。官方 pypdf 7.2.0 通用 wheel 共 428,449 字节，SHA-256 为 `5edb9b033dd55cecead9303370e6854c1a3b979669bde1c46024cde0228405b1`。Windows 11 22631 的 `SpeakAI` Python 3.12.16 使用 `pip install --no-index --no-deps` 从该 wheel 安装，前后依赖清单确认只增加 pypdf。DOCX 使用 Python 标准库 ZIP/XML 提取正文。[发布文件与许可](https://pypi.org/project/pypdf/7.2.0/)
- 从 `scripts/start-local.ps1` 启动，执行 `node tests/verify_browser_recording.mjs <PowerShell> <Edge> <R02 WAV> <R08 WAV>`。在 Edge `158.0.4370.45` 通过网页导入三种合成文件。混合 PDF 跳过第 2 页，纯扫描件报错后保留当前校对稿。修改正文并保存后，R02 首读及 R08 重读流程和重启后的正文均可恢复。在已有首读和重读界面取消导入后，原编辑内容、链接与录音都保留。实际记录在 `local/cache/app/browser-recording-1796451183293/acceptance.json`。
- 应用测试 39 项、ASR 19 项、TTS 3 项、音素 4 项、Node 3 项及 `pip check` 通过。额外核对了压缩流和内嵌 PDF 表单超限、分块上传超限、DOCX 表格顺序、段落格式和不换行连字符。Git 状态、差异、提交号和本机数据忽略规则已检查。
- 默认本机服务已更新。现场用三种文件调用预览，未增加保存记录。已有文章版本仍能打开，原首读和第三次正式重读的 WAV 均返回 200。运行记录在 `local/cache/app/document-live-20261205T061305059Z/running.json`。第二台 Windows 部署仍按课程交付阶段实测。

## E021 · 2026-12-05 · 按文章找回历次首读与重读

- 基线 `3266d5ab5a62fde71eefc7cc37ce09d2fbd513cc`，阶段提交 `8608ac5b659c4dffb1b619906ac62b82c3517c48`。练习历史跨文章原版本列出首读、保存时间、录音时长和关联重读次数。用 SQLite 的保存顺序每页读取 20 条。接口测试覆盖 23 条记录、翻页期间新增记录、不同文章隔离、原始版本和已保存重读。[草稿 PR #13](https://github.com/bxcmars/SpeakAI/pull/13)
- Windows 11 22631、`SpeakAI` Python 3.12.16、SQLite 3.54.1、Edge `158.0.4370.45`。沿用 `scripts/start-local.ps1` 和 `node tests/verify_browser_recording.mjs <PowerShell> <Edge> <R02 WAV> <R08 WAV>`。重启后历史显示第 2、2、1 版三条记录，初始重读次数为 0、0、1。通过历史打开第 1 版仍读到当时的 `class`，首读与原重读可播放。新增重读后返回列表，次数更新为 2，且同版首读的链接可区分。记录在 `local/cache/app/browser-recording-1796462634727/acceptance.json`。
- 默认本机服务已更新。实际用户首读仍指向文章第 1 版，历史列出已保存的关联重读。原首读与用户确认的第三次正式重读分别核对了本机 WAV 哈希。运行记录在 `local/cache/app/history-live-20261205T092356350Z/running.json`。
- 应用 41 项、ASR 19 项、TTS 3 项、音素 4 项、Node 3 项及 `pip check` 全部通过。Git 状态、差异、提交号和本机数据忽略规则已核对。

## E022 · 2026-12-05 · 本机模型切换与独立适配

- 基线 `8608ac5b659c4dffb1b619906ac62b82c3517c48`，阶段提交 `707fa04aeee379bd7d7cbee667ff2772227ff485`。识别、示范音和停顿分析通过独立接口注入。选择 ASR 引擎和权重的启动配置与 Kokoro 资产分开。报告记录实际引擎、模型、设置和资产 SHA-256。浏览器显示识别模型，跨模型重练标出识别口径变化。[换模说明](../server/README.md#更换本机语音模型) · [草稿 PR #14](https://github.com/bxcmars/SpeakAI/pull/14)
- 在 Windows 11 22631、`SpeakAI` Python 3.12.16 的隔离数据库中，运行 `python -B tests/verify_model_switch.py (Get-Process -Id $PID).Path`。先用 faster-whisper 1.2.1、CTranslate2 4.9.1，再切到既有 whisper.cpp Windows CPU x64 CLI（实际打印 1.9.6），随后切回。两套引擎分别使用既有 CTranslate2 和 GGML `base.en` 权重，4 个 CPU 线程、英语和 beam 5。两套本机资产的来源与 MIT 许可见 E003。模型报告保存权重哈希与运行配置，whisper.cpp 另记录 CLI 和随包的 whisper、ggml DLL 哈希。
- 用同一条 R02 M4A 提交三次，完整请求用时 `1.516`、`2.047` 和 `1.641` 秒，包含各自启动后的推理。三次保存的 PCM 相同，转写相同，均有 11 个可同步原文词。Silero 句间停顿均为 `4.224–4.608` 秒。换模后原报告响应、原声和 Kokoro 缓存文件时间戳一致；在新引擎下提交 R08 重练并切回后，仍可查到两轮的模型身份及回放。记录在 `local/cache/app/model-switch-20261205T093927942887Z/acceptance.json`。这组用例用于换模回归，识别准确率继续沿用 E003 的同批参考方法。
- 应用 46 项、ASR 19 项、TTS 3 项、音素 4 项、Node 3 项及 `pip check` 通过。Edge 验收检查首读、重读的实际模型标识、录音回放及历史，结果在 `local/cache/app/browser-recording-1796463571203/acceptance.json`。默认本机服务已更新并使用 faster-whisper，原首读与第三次正式重读 WAV 的哈希复核一致。启动记录在 `local/cache/app/model-providers-live-20261205T093930758Z/running.json`。云端增强和授权要求纳入设计。

## E023 · 2026-12-05 · 同口径的多轮首读对比

- 基线 `707fa04aeee379bd7d7cbee667ff2772227ff485`，阶段提交 `8d7cfc8b85e0ec1bf550a4fafbe69ce330162d9d`。练习历史可选择基准和对照两次整篇首读，查看录音时长、识别词数、每分钟识别词数及疑似漏读提示。依据原文章版本、评测版本和完整的 ASR 模型配置判断是否可比。[本机操作](../server/README.md#对比两次首读) · [草稿 PR #15](https://github.com/bxcmars/SpeakAI/pull/15)
- 在 Windows 11 22631、Edge `158.0.4370.45` 下，通过 `scripts/start-local.ps1` 和 `node tests/verify_browser_recording.mjs <PowerShell> <Edge> <R02 WAV> <R08 WAV>` 检查浏览器。对比的两次首读使用同一完整的 R02 样本，一份来自模拟麦克风采集，一份直接提交完整 WAV。测试列表显示时长 `11.3` 和 `10.0` 秒、识别词数 `14` 和 `13`。核对两份完整录音、点击同页片段时暂停整段播放、旧文章版本提示，以及返回历史后刷新重读次数。结果在 `local/cache/app/browser-recording-1796464667458/acceptance.json`。
- 疑似漏读按原版词和字符区间配对。同一处在另一轮有匹配词时间时，可回听对应片段。识别词速按整个录音时长估算。这些数据用于结合原声核对转写。
- 应用 51 项、ASR 19 项、TTS 3 项、音素 4 项、Node 3 项及 `pip check` 通过。Git 状态、差异、提交号和本机数据忽略规则已核对。默认本机服务已更新，现有旧首读对比返回模型配置缺失。原首读及第三次正式重读的 WAV 哈希与保存文件一致。启动记录在 `local/cache/app/reading-comparison-live-20261205T095756953Z/running.json`。

## E024 · 2026-12-05 至 12-06 · 正式前端、断网验收与逐词高亮

- 依据三张参考图实现朗读训练、文章库和学习记录，复用已有的导入、示范、录音回听、停顿、重读和历史接口。阶段提交为 `5ef1f82`。之后的 `0047d61` 用示范 WAV 自身的词时间驱动高亮、暂停、拖动、变速和正文滚动。两项成果随 PR #18 整合入 `main`（`6c4b771`）。[前端验收](../design-qa.md) · [PR #16](https://github.com/bxcmars/SpeakAI/pull/16) · [PR #17](https://github.com/bxcmars/SpeakAI/pull/17) · [PR #18](https://github.com/bxcmars/SpeakAI/pull/18)
- AI 按用户参考图整理布局和验收用例，评分区采用实际可回听的指标。Windows 11、`SpeakAI` Python 3.12.16 和 Edge `158.0.4370.45` 下，用已有的 R02、R08 真人录音作为模拟麦克风输入，四种视口覆盖三页共 12 项布局检查。用户要求断网复跑，实际断开外网后完成新练习、服务重启和回放，网络随后恢复。断网结果记录的是 `5ef1f82` 当时的版本；逐词高亮另核对了 6 个词、0.75×、拖动与切句。整合阶段通过 53 项应用测试、26 项模型实验测试和 8 项 Node 测试。
- 网页原图归档为 `local/evidence/E024-01-training.png`、`E024-02-library.png` 和 `E024-03-records.png`。断网与恢复回执为 `E024-04-offline-run.json`，其网页原图与回放核对来自 `local/cache/app/frontend-1796475449458/`。第二台 Windows 电脑的部署复现仍待现场验收。

## E025 · 2026-12-07 至 12-08 · 根路径、朗读问题回听与学习功能扩展

- 用户要求直接输入 `127.0.0.1:8765`。提交 `26ae3a2` 让根路径的 GET、HEAD 返回 307 跳转到 `/app/`，默认端口实测最终返回 200。提交 `d465b0d` 接入疑似替换、重复、增读的原声回听，扩展示范音的英美音色、段落与全文续播、单词播放和高亮，并完成按薄弱点重练、历史趋势和文章删除与恢复。此前两项 PR 的合入路径最终由 PR #23 进入 `main`，合并提交为 `0babc37`。[PR #19](https://github.com/bxcmars/SpeakAI/pull/19) · [PR #20](https://github.com/bxcmars/SpeakAI/pull/20) · [PR #23](https://github.com/bxcmars/SpeakAI/pull/23)
- AI 将用户的剩余功能截图拆为可验证入口。用 faster-whisper 处理既有真人样例 R03、R04、R05，分别得到 `notice → count`、`notice notice` 和增读 `quickly`，逐采样核对回放。whisper.cpp 把 R03 转写为 `kinda`，保留这个引擎差异。Edge `158.0.4370.61` 用 R02、R08 验证首读、回听、重练、重启、文章恢复和 12 个布局。根路径阶段 54 项测试通过，功能扩展阶段 79 项 Python、8 项 Node 测试通过。[正式网页扩展验收](../design-qa.md#朗读与学习功能扩展)
- 示范高亮和扩展训练页原图为 `local/evidence/E025-01-demo-word-highlight.png`、`E025-02-training-expanded.png`。浏览器回执和根路径访问日志为 `E025-03-edge-acceptance.json`、`E025-04-root-redirect.log`。

## E026 · 2026-12-08 · SpeechOcean762 短句评分与证据降级

- 用户指定复用现有本机 HuBERT、报告和测试，按官方说话者分组校准。`05a0270` 与 `2c4fdc7` 接入短句范围和离线数据转换。沿用五位独立专家标注，保留原始标签和逐音素类别。官方训练与测试各 2,500 条、125 位说话者，未发现跨组说话者或音频重复。正式短句与整篇朗读分别校准，原有语速、停顿及回放保留。[PR #21](https://github.com/bxcmars/SpeakAI/pull/21) · [转换和复跑命令](../experiments/pronunciation/README.md#speechocean762-短句评分)
- 沿用原门槛。测试组在旧模型适用范围内，发音准确度、综合分、元音和辅音依次有 635、631、604、634 条可比样本，PCC 分别为 0.304、0.515、0.247、0.205，MAE 分别为 6.08、5.55、2.66、1.63 分。四个维度均未达启用标准。AI 检查排除原因时保留 ASR 词时间、词典覆盖和配对证据数据，避免把非适用录音计成有效评分。
- 107 项 Python 和 19 项 Node 测试通过。Edge 对真实短句 `000010011` 显示声学证据不足，对 `013090179` 显示等待校准，继续展示可用反馈。原图为 `local/evidence/E026-01-short-insufficient-evidence.png`、`E026-02-short-awaiting-calibration.png`，官方审计为 `E026-03-official-short-audit.json`；原始 Edge 回执在 `local/cache/app/frontend-1796693942580/acceptance.json`。

## E027 · 2026-12-08 · Pronunciada 三种精度专项验证

- 用户指定集中验证 Pronunciada。独立实验提交 `2896179`，基于 PR #21，使用 Windows 11 23H2、`SpeakAI` Python 3.12.16、ONNX Runtime 1.32.0 CPU。按用户确认将安装包和权重保存在 `local/models/pronunciada/` 并校验 SHA-256，实验环境隔离安装。使用同一批 128 条官方训练样本对比 Q4、FP16 和 FP32，按两个句级维度的平均 MAE 锁定 FP16，再完成官方测试。AI 核对上游模型选择记录后，将 SpeechOcean762 作为同集复现，分开记录本机真人案例。[PR #22](https://github.com/bxcmars/SpeakAI/pull/22) · [完整实验报告与命令](../experiments/pronunciation/pronunciada-evaluation.md)
- 新旧模型在各维度的同一有效样本上对照。发音准确度 MAE `6.08 → 4.55`，综合分 `5.55 → 4.65`，元音 `2.45 → 3.47`，辅音 `1.61 → 2.39`。句级准确度在官方全测试组覆盖 `2,497/2,500`。完全错配文本仍可生成原生分，成为下一阶段的有效性反例。正式启用维度为 0。126 项 Python、19 项 Node 和现有网页 Edge 回归通过。
- `local/evidence/E027-01-installation.png` 与 `E027-02-offline-inference.png` 由实际本机安装/推理日志排版生成，原终端输出与门槛审计归档为 `E027-03-windows-installation.txt`、`E027-04-release-gate.json`。全量指标和逐说话者统计在 `local/reports/pronunciada/official-fp16.metrics.json`。

## E028 · 2026-12-08 · 本机影子评测、最少人工验证与自然长文对照

- 用户将独立验证改为复用公开标注、自动异常和六条真人端到端验收。提交 `e25d718` 将固定 Pronunciada 1.3.0 FP16 接到首读和重练后的离线影子任务。AI 审查用实际对齐逻辑复现重复词里漏掉一词仍可能通过的歧义，加入有序词核对。原有 ASR 误把 `aloud` 等词识别错的正常录音仍会被误拒，已留作反例。综合分单独列出，雷达保持至少三个有效能力轴，Pronunciada 正式启用维度仍为 0。[PR #24](https://github.com/bxcmars/SpeakAI/pull/24) · [影子评测报告](../experiments/pronunciation/pronunciada-shadow-results.md)
- 16/16 项自动对照通过。完全错配的原生准确度、综合分仍为 `34.24`、`29.76`，应用拒绝产生有效影子分。四种内容改动都给出了预期原文位置和可播放 WAV。两段 LibriSpeech-Long 连续录音最终有效覆盖 `179/184` 和 `171/243` 词，分窗口后的峰值内存为约 `569–598 MiB`，整段直跑为 `1.92–4.01 GiB`。L2-ARCTIC 的小样本音素错误召回率为 `1.35%`；OpenEnded 的 12 条自由回答实验，两轴置信区间均跨零。长文本实验验证了处理能力，全文分数仍缺独立标签。[公开语料与复现](../experiments/pronunciation/pronunciada-public-validation.md)
- 144 项 Python、19 项 Node 测试通过。Windows Edge 的 `tests/verify_frontend.mjs` 用 R02、R08 通过 12 个布局检查和 3 条私有回执核对。`local/evidence/E028-01-ai-development-review.png` 是实验复盘图，`E028-02-shadow-edge-training.png` 是实际 Edge 原图，`E028-03-shadow-edge-acceptance.json` 和 `E028-04-robustness-audit.json` 是源回执的校验副本。自然长文和 OpenEnded 的复跑结果在 `local/reports/pronunciada/long-natural-comparison-final.json` 与 `openended-transfer-verified.json`。
- 实体麦克风验收实例已导入两篇稿件。本次补记时重新运行 `python -B -m experiments.pronunciation.pronunciada_acceptance`，短文组 `0/4`、长文组 `0/2`，P01–P06 仍待录制和回听。正式评分继续等待足够独立证据和人工审查。[六条录音指南](../experiments/pronunciation/pronunciada-acceptance/README.md)

### E024–E028 课程报告取材

- 周报可按实际日期引用 E024–E028，分别写页面验收、功能扩展、短句门槛核对、模型选型和影子接入。两条适合展示的排错链是 E026 的短句回退，以及 E027 到 E028 的「错配原文仍出分 → 有序对齐检查 → 自动对照复测」。写长文结果时引用 E028 的定稿覆盖率和内存。
- 本机归档清单 `local/evidence/E024-E028-checksums.csv` 记录 20 项证据的来源、SHA-256、大小及 PNG 尺寸，其中 11 张图片通过格式核对。`local/evidence/E027-E028-codex-excerpts.md` 保留真实对话的文字摘录和消息 ID。课程要求的 Codex 窗口原图仍待从原对话手动截取，复盘图和 Edge 原图各自有来源标记。

## E029 · 2026-12-08 至 12-12 · 六条实体麦克风验收

- 用户按 P01–P06 操作稿完成两篇文章的六条录音。12 月 12 日在 `f510cd8` 上运行 `python -B -m experiments.pronunciation.pronunciada_acceptance`，核对到短文 4/4 条、长文 2/2 条，同组原文版本和录音范围符合预期。P03 对应 P02 的第一句，P06 对应 P05 的第二段第三句，两组重读都可从首读的重读列表访问。[验收用原文和操作稿](../experiments/pronunciation/pronunciada-acceptance/README.md)
- 在本机验收入口 `127.0.0.1:8766` 核对。六份报告与数据库一致，六条完整 WAV 回放均返回 200，字节与本机保存文件一致。15 个疑似问题回放和 P05 的首、中、尾三个词级窗口均与原始 PCM 对应。六份 Pronunciada 1.3.0 FP16 影子回执均完成。回放文件核验和用户听感分别记录。
- P02 按操作稿应漏读 `fresh`，ASR 却识别出 `fresh`，只提示 `shared → shut`；因此漏词定位和 P03 的这处首读对照未通过，重读保存与回放通过。P04 的完全错配仅匹配 3/16 个目标词，影子流程拦截了本次评分。P05 的 84.58 秒录音生成 7 个窗口，5 个具备有效证据，覆盖 61/148 个目标词（41.2%），整篇分数仍需单独验证。P01、P03、P06 的短句或整条回执也因内容差异或对齐歧义未产生有效候选分。六条属于实机端到端验收，正式数值评分的独立验证状态仍待补。
- 审计和三张 Edge 原图分别归档为 `local/evidence/E029-01-microphone-audit.json`、`E029-02-short-first-read.png`、`E029-03-short-retry.png`、`E029-04-long-article.png`，完整性清单为 `E029-checksums.csv`。截图于 12 月 12 日用 Edge `158.0.4370.61`，在 1540 × 940 视口重开原验收数据库已有报告取得。P05 原图可见横向滚动、右侧内容被截，保留作长文布局的复现证据。音频、真实回执和图片都留在本机。写课程报告可把 P02 的漏词误判和 P04 的错配拦截并列说明，并引用 P05 的真实覆盖率。

## E030 · 2026-12-12 · Pronunciada 评分产品化

- 从 PR #24 的 `3ef2cec97d1feb3139f9508d3b7d6b1d18a2ea14` 开始。重跑 `python -B -m experiments.pronunciation.pronunciada_acceptance` 得到 6/6 条录音和完整影子回执。两组首读与重读关联保留，P04 错配被拒。P02 的 `fresh` 漏读识别和对应 P03 对照仍失败。E029 原声核对留档可用于展示成功和失败路径。
- AI 辅助定位了音素漏报的主要原因。77 个人工错误仅三处未配对，其余漏报已有模型分。开发组冻结阈值后，L2-ARCTIC 同一留出组召回从 2.22% 升至 31.11%，精确率 63.64%。公开短句的 5–20 词发音准确度配对 1,846/2,113 条，校准后 MAE 6.07。将人评一致性、模型性能和单录音证据分别记入审查表。正式启用维度为 0。[音素根因](../experiments/pronunciation/pronunciada-phone-diagnosis.md) · [数值复算](../experiments/pronunciation/pronunciada-score-validation.md)
- P05 同 WAV 的有效覆盖从 61/148 词升至 128/148 词，分窗推理由 1.18 秒变为 1.79 秒。两段公开自然长文一段保持 179/184 词，另一段由 171/243 升至 236/243 词。课程报告可将 E029 的截断原图与 E030 的桌面报告原图配对，并用 86.5% 说明已评分片段的范围。正式全文分缺独立人评。[产品化审查](../experiments/pronunciation/pronunciada-product-review.md)
- 本机通过 164 项 Python、21 项 Node、12 个 Edge 页面布局和两个 P05 布局。Edge 使用本机既有 WAV 验证短句参考、P05 覆盖、重练、回放与历史，缓存通过固定版本和 SHA-256 核验。保留原图、原始日志和回执到 `local/evidence/E030-*`，条目与哈希见 `local/evidence/E030-checksums.csv`，命令见 `local/evidence/E030-repro.md`。本轮记录 AI 协作和排错过程，Codex 原对话截图与第二台 Windows 电脑部署待核对。

## E031 · 2026-12-13 · 首读重读回放和声学证据复查

- 从 PR #25 的 `a7a5c5f` 开始，验收代码 `9ddfdb337688ff82653bba5c84c1b2c9a839c6d8`。沿用 Pronunciada 1.3.0 FP16 和冻结规则。复用本机录音与公开人工标注，未新增真人录音。AI 辅助排查了 P02 转写、等价编辑路径和词时间。整段和五次独立裁切均识别出 fresh，局部独立音素证据不足。报告保留原转写，提示核听 1.10–3.52 秒上下文，未判定确定漏读。
- P03 的原始父记录正确，首读缺少漏词项导致逐词对照为空。旧库只读复查、重新提交、首读与重读原声回放均通过。108 条公开剪词中 30 条提示漏读，20 条提示替换，58 条无法唯一定位。剪词实验未复现 P02 补词，不能代表自然漏读准确率。
- 新 18 人、108 条 L2-ARCTIC 实录有 3,258 个可比音素。冻结规则命中 116、误报 146、漏报 252，召回 31.52%，精确率 44.27%。三条长文按相同声学证据口径从 533/575 提高到 546/575。学习参考默认关闭，正式评分启用 0 项。第二台 Windows 等模型通过本机上线审查后再验证。
- 本机空缓存安装、哈希校验、缓存推理、Python 173 项、Node 22 项、16 组回归和 Edge 14 个布局通过。2026-12-13 用 Edge 159.0.4402.55 在回环服务 `/#training?attempt=…` 重放原 WAV。桌面报告视口 1540 × 940，截图和验收 JSON 来自本机 `local/cache/app/frontend-1797095801611`，原数据库与重建报告分开保存。课程可对照 `local/evidence/E031-review-first.png` 和 `E031-review-retry.png`。16 项本机证据见 `E031-checksums.csv`。[命令、对照表和失败分析](../experiments/pronunciation/pronunciada-reading-review.md)

## E032 · 2026-12-13 · CROTTC-IF 独立实验

- 基线 PR #26，验收提交 `848e0952da83b64db7c34b1fc3f731d0d64d44e3`。[复现命令](../experiments/pronunciation/crottc/run.md)和[版本与授权记录](../experiments/pronunciation/crottc/sources.json)。开发机 CPU 与 RTX 4060 各完成 206 条公开录音。候选未达预设条件，权重授权未确认，未启用纠错或变更评分。
- P05 整段 CUDA 推理约 71 分钟仍无输出，按要求停止并记录性能失败。CPU 与 GPU 各 11 个已有窗口分别归档。Python 191 项、Node 22 项、Edge 12 个布局通过，跳过长文复测。
- 本机证据索引 `local/evidence/E032-checksums.csv`。原始交流截图 `E032-01-codex-dual-model.png` 记录了双模型分工的讨论。停止记录为 `E032-P05-stop.json`。
