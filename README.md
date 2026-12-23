# SpeakAI

Local-first English article reading and pronunciation coach.

SpeakAI 是面向英语学习者的本地文章朗读教练。学生导入自己的英文文章，听示范、录下朗读，再根据报告定位到具体词句，听回原录音并重练。核心推理在 Windows 本机完成，日常练习无需第三方 API Key。

## 第一条验收样例

> I usually read aloud after class. It helps me notice the words I miss.

1. 导入短文，核对两句话，播放第一句示范。
2. 在「首读评测范围」选择「全文」（默认跟随示范，也可单独选择单词、句段或段落）。首读故意漏掉第一句的 **aloud**，第二句正常读完。
3. 查看报告能否标记疑似漏读。点击 **aloud** 应回听到录音中相邻的 **read after**。
4. 选择 **aloud** 所在的完整句段重读。重读范围由原文标点划分。重新打开文章，核对两轮录音都能播放，并比较 **aloud** 的识别结果。

这是朗读主流程的验收样例。同一段短文也用于示范音合成对照。

## 项目文档与数据验证

- [项目目标与验收要求](SpeakAI_项目目标与完整实施规划需求.md)
- [实施路线与测试方案](docs/superpowers/specs/2026-12-02-speakai-design.md)
- [课程要求和评分细则](专业导论实践大作业要求和评分细则.docx)

公开语料可用于扩大现有验证范围。选用时记录实际版本、来源、许可和引用。

| 候选数据集 | 验证用途 |
| --- | --- |
| [SpeechOcean762](https://www.openslr.org/101/) | 发音评测与专家标注对照 |
| [L2-ARCTIC](https://psi.engr.tamu.edu/l2-arctic-corpus/) | 人工标注子集的音素错误分析 |
| [Mozilla Common Voice](https://common-voice.github.io/common-voice-docs/en/datasets/) | 转写表现及不同说话者和口音的复核 |
| [LibriSpeech](https://www.openslr.org/12/) | 按需补充语音识别基准 |

公开语料覆盖不到的情况，可补录经同意的真人样例。真实麦克风、转写、原文对齐、问题回听和重练历史用真人录音验收。合成样音用于复核播放、缓存和时间轴，文本构造案例用于复核对齐逻辑。各类样例的结果分别记录。

## 当前阶段

仓库准备的 PR 已合并。已完成核心模型初测，文章库后端在独立分支通过本机验收。应用示范音首选 Kokoro ONNX。两套 ASR 引擎已完成六条真人样例的对照，按本批预设朗读稿计算，faster-whisper 暂为后续主流程首选。R02 的漏读回放和 R06 的扩展回放已通过人工核听。R01 的 `aloud` 误识别与 10 dB 白噪声下的漏检保留为回归样例。声学初测已对照 R02、R06 的人工停顿标注，Silero VAD 检出两处，WebRTC VAD 在本次设置下未检出。句间停顿暂用 Silero。MFA 的 R02、R06 两处 `/f/` 回放通过核听。R07 的 `van` 词首人工选区与 MFA 的音素区间相隔 110 毫秒，HuBERT 的候选帧落在选区内，最高概率类别为 `W`。音素实验先保留可回听证据和人工区间。[TTS 实验指南](experiments/tts/README.md) · [ASR 实验指南](experiments/asr/README.md) · [实践进展记录](docs/progress.md) · [文章库实施计划](docs/superpowers/plans/2026-12-04-article-library.md)

文章库 PR #3 已合并。第 4 阶段的首句示范和 R02、R06 漏读回放均已通过人工核听。真人重练 R08 已关联 R02，重启后两轮录音和报告均能访问。用户确认 R08 原声中的 `aloud after class` 完整清楚，两套本机引擎仍将 `aloud` 转写为 `a lot`。R08 保留为 ASR 误识别回归样例。[本机播放步骤](server/README.md#按句播放示范音) · [首读步骤](server/README.md#上传首读并回听疑似漏词) · [重读步骤](server/README.md#重读原文句段并对照首读) · [重练 PR #6](https://github.com/bxcmars/SpeakAI/pull/6)

浏览器录音验收页已接通首读、试听确认、疑似漏词回放和重练。Windows Edge 使用 R02、R08 模拟麦克风通过了端到端及重启回放验收。真人第三次录音已关联原首读，可作为整句重读回放。该录音的两套 ASR 转写均偏离目标，麦克风输入和转写待复核。[浏览器录音步骤](server/README.md#浏览器录音验收) · [浏览器录音 PR #7](https://github.com/bxcmars/SpeakAI/pull/7)

重读以原版文章中按标点划分的完整句段为范围。网页可以直接选句，也可以从词级提示打开所在句，示范与评测使用同一范围。[按标点重读 PR #8](https://github.com/bxcmars/SpeakAI/pull/8)

用户已确认真人录音与回放验收通过。评测深化阶段已接入本机停顿检测。新报告列出停顿起止时间、时长和上下文回放。R02、R06 的网页显示、逐采样回放及重启复核已通过。[停顿反馈 PR #9](https://github.com/bxcmars/SpeakAI/pull/9)

正式网页已接通文章库、朗读训练、学习记录和示范音逐词高亮。本机 Windows 已实际断开外网，使用 R02、R08 作为 Edge 模拟麦克风输入跑通一轮新练习，并在断网期间重启、核对两轮回放。正式页的实体麦克风与同学电脑部署仍待复现。[正式网页运行说明](server/README.md#正式网页) · [前端验收](design-qa.md)

Pronunciada 1.3.0 FP16 可随本机首读和重练运行影子模式，回执写入 `local/reports/pronunciada/shadow/`。可选的学习参考在「朗读训练 → 查看朗读报告 → 发音分析」展示符合条件的完整短句发音准确度，或文章已覆盖片段的发音准确度和词数。正式数值按逐维独立验证结果审查启用。开发者已完成六条端到端录音。[模型准备与学习参考](server/README.md#pronunciada-影子评测与学习参考) · [六条真人验收](experiments/pronunciation/pronunciada-acceptance/README.md) · [评分产品化审查](experiments/pronunciation/pronunciada-product-review.md)

遇到转写和音素时间不一致的提示，在「待改进内容」回听上下文，再打开同一句重读报告中的「首读」和「重读」。重读转写匹配只说明识别结果，不能凭此判断发音改善。学习参考默认关闭，正式评分仍待验证。[漏词复查、独立说话者与长文实测](experiments/pronunciation/pronunciada-reading-review.md)

[Pronunciada 与 CROTTC-IF 离线实验命令](experiments/pronunciation/crottc/run.md)仅供独立研究。日常安装和朗读流程不加载 CROTTC-IF。

| 项目 | 验证状态 |
| --- | --- |
| 环境与依赖 | `SpeakAI` 使用 Python 3.12.16。`pip check` 通过，Kokoro ONNX 0.6.1 和 Piper TTS 1.8.0 均可导入，ONNX Runtime 可使用 CPU。 |
| 模型下载 | 已完成。`local/models/tts/` 中的 6 个文件通过复核，4 个二进制文件的 SHA-256 与清单一致，2 个 Piper 配置通过结构校验。 |
| 样音合成 | Kokoro 和 Piper 均完成完整 CPU 对照。每套保存 16 份 WAV 和 48 次用例计时，覆盖相同文本、口音类别和速度设置。 |
| 人工核听 | 已完成 16 组单人 A/B 核听。12 组有明确偏好，Kokoro 10 组、Piper 2 组。英式慢速单词及慢速数字、缩写用例保留为复核样例。 |

## 开发环境与协作

在 Windows 的 PyCharm 中选择「打开」，打开包含本 README 的仓库根目录。使用底部 Terminal 的 PowerShell，在仓库根目录核对当前分支、已有改动、远端和提交：

```powershell
git status -sb
git remote -v
git rev-parse HEAD
```

1. 开始新阶段时，保留已有改动，从最新 `main` 创建短分支，例如 `codex/tts-benchmark`。已有阶段分支时，在该分支继续。
2. 按实施顺序运行当前阶段的验收样例。核心模型阶段共用 SpeakAI Conda 环境，按 [TTS 实验指南](experiments/tts/README.md) 或 [ASR 实验指南](experiments/asr/README.md) 运行。朗读主流程阶段从网页入口运行上面的两句样例。
3. 每次阶段验收执行 `git rev-parse HEAD`，记录提交号、环境、命令、输入、实际输出和待人工核对项。提交前检查 `git status -sb`、`git diff --check` 和下文的忽略规则。
4. 将短分支推送到 GitHub，向 `main` 发起 PR。说明实际改动、验收命令和结果。复核时检出 PR 对应提交，按同一输入重跑，并记录差异和待验证项。复核通过后合并。

## 实施顺序

| 阶段 | 通过条件 |
| --- | --- |
| 1. 仓库准备 | 记录仓库基线提交，完成一次短分支 PR 复核与合并 |
| 2. 核心模型实验 | 先用同一段英语比较 Kokoro ONNX 和 Piper，留下英美声音样音、命令、耗时和盲听记录。随后分别比较 ASR 词时间和音素声学证据 |
| 3. 环境与文章库 | 按实测选择依赖。按说明启动应用，重启后能打开校正过的文章 |
| 4. 朗读主流程 | 用上面的两句短文跑通示范、录音、疑似漏词回听与重练 |
| 5. 深化评测 | 验收 TXT、DOCX、文本 PDF，复核词级同步、停顿和音素反馈，记录误报实例 |
| 6. 历史与交付 | 对比多次练习。在同学的 Windows 电脑复现部署，断网完成一次新练习并记录结果。整理源码、PPT 和 3–5 分钟演示视频 |

## 本机文件

相对路径均以仓库根目录为起点。运行到对应阶段再创建目录。

| 路径 | 用途 |
| --- | --- |
| `local/models/` | 模型权重、声音包及词典 |
| `local/data/` | 导入原文、语料和人工标注 |
| `local/audio/` | 示范音频、首读和重练录音 |
| `local/db/`、`local/cache/` | SQLite 数据库、推理和播放缓存 |

提交前运行 `git status --short` 检查文件清单。可用 `git check-ignore -v -- local/audio/attempt.wav local/models/model.onnx` 验证两条路径的忽略规则，无需下载模型或创建录音。

## 课程交付

第 14–16 周在同一份 Word 周报末尾追加本周进展。每次技术实验记录输入编号、版本、命令、预期与实际结果，保留真实的 AI 交互截图、失败案例和复测证据。最终源码包排除模型与数据。
