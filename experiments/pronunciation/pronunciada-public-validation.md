# Pronunciada 公开语料验证记录

2026-12-08 · Windows 本机 · Pronunciada 1.3.0 FP16

正式朗读评分需要同领域、同量表的独立人评。优先用已有数据完成可核对的声学定位与工程验证，真人端到端验收只检查使用流程和原声证据。可公开取得的替代材料没有同时覆盖同领域朗读、多个独立评审、全部评分轴和长文章。保留各指标实际支持的结论及仍缺少的证据。[PR #22 评测报告](pronunciada-evaluation.md)

## 上游数据使用

- **SpeechOcean762**。英语回归、校准使用官方训练组。官方测试组用于上游跨轮次报告与模型精度选择。本轮直接复用 SpeakAI 固定 FP16 的复现回执，同语料镜像共用这项数据来源记录。[上游许可与拟合审计](https://github.com/moglearn/pronunciada/blob/v1.3.0/docs/LICENSING.md#4-datasets) · [上游结果与数据选择说明](https://github.com/moglearn/pronunciada/blob/v1.3.0/results/SCOREBOARD.md#how-to-read-this) · [OpenSLR 官方数据](https://openslr.org/101/)
- **L2-ARCTIC 与 EpaDB**。早期英语词级模型用过两者的训练组，音素模型选择也曾参考。2026-11-17 上游重新拟合词模型及其下游、重做音素候选选择，声明当前发布件没有用两者训练、校准或选型。上游仍在两者训练组上选择仅供基准报告的 F1 阈值，并公开测试组表现。ZIPA 主干论文也把 L2-ARCTIC 的标准和人工听辨音素作为评测。这是已知上游评测的跨语料对照，适合检查固定模型的音素证据，不足以证明全新留出结果。[上游许可与拟合审计](https://github.com/moglearn/pronunciada/blob/v1.3.0/docs/LICENSING.md#3-non-commercial-data-l2-arctic-epadb) · [ZIPA 训练和评测论文，表 1](https://aclanthology.org/2025.acl-long.961/)
- **LibriSpeech-Long**。源于 LibriSpeech 开发、测试录音。ZIPA 公布英语训练有约 961 小时 LibriSpeech，且论文也报告 LibriSpeech 的测试。没有对本次样本和主干各训练文件做逐录音去重。用连续真实朗读检查长文本时间、对齐与资源，不从无人工评分的录音得出评分精度。[ZIPA 论文，附录 A.1](https://aclanthology.org/2025.acl-long.961.pdf#page=14) · [LibriSpeech-Long 原发布](https://github.com/google-deepmind/librispeech-long)
- **MRPL2、OpenEnded、UME-ERJ、AI Hub 韩国学习者英语语料**。在固定版上游资产审计、评分基准目录及 ZIPA 论文公开的语料说明中没有找到这些语料的使用记录。公开说明无法排除未列名来源、早期实验或录音重叠。记录为“未发现公开使用记录”，使用前仍需核查录音、说话者与量表。[上游固定版数据审计](https://github.com/moglearn/pronunciada/blob/v1.3.0/docs/LICENSING.md#4-datasets) · [上游固定版基准](https://github.com/moglearn/pronunciada/blob/v1.3.0/results/SCOREBOARD.md#how-to-read-this)

## 标注与获取核对

| 语料 | 人工标签和实际可验收内容 | 许可、获取和本轮决定 |
| --- | --- | --- |
| SpeechOcean762 | 五名专家对 5,000 条短句给出句、词与音素级标注。用于复用 PR #22 的相关、误差、覆盖率和分歧分析。 | 官方 CC BY 4.0，本机已有。沿用官方说话者划分和历史回执。 [官方数据](https://openslr.org/101/) |
| L2-ARCTIC v5.0 | 24 人、6 种母语，3,599 条短句有人工订正的词界、音素界和替换、删除、增读标签。可比较规范参考音素和时序，估计错误检测与回放区间。人工订正的标注与原始自动对齐文件分开。 | CC BY-NC 4.0，课程研究用途。原发布表单或 v5.0 数据镜像可获得原始 TextGrid，不能用数据浏览器中标有更宽许可的派生元数据覆盖原许可。 [发布与许可](https://psi.engr.tamu.edu/l2-arctic-corpus/) · [标注细节](https://psi.engr.tamu.edu/l2-arctic-corpus-docs/) · [v5.0 文件镜像](https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0) |
| MRPL2 v1.1 | 23 人、14 种母语、4,500 条，人工 TextGrid、词原文、规范和实际读音音素序列。适用于错误检测，标注目标为现代英式 RP，需要事先映射可接受的英美变体。 | CC BY 4.0，但 Zenodo 的文件需要登录申请。当前仅做来源核对。 [发布与访问状态](https://zenodo.org/records/22690685) |
| OpenEnded | `human_test.csv` 为 250 个匿名说话者 ID、1,000 条真实回答，保存三名评审的 1–5 分及均值，并按协议讨论大分歧。准确度同时衡量语法、词汇和发音，流利度与韵律也属于自由回答场景。可做这些维度的迁移探索。训练组和开发组是 Gemini 伪标签。 | CC BY 4.0。公开语料，无朗读目标文本。若做迁移试验，在本机转写后保存参考来源与转写置信情况，使用人工测试组，单独报告。 [语料卡](https://huggingface.co/datasets/yuwchen/OpenEnded) · [人工量表、数据划分](https://arxiv.org/html/2609.15666v1#S2.SS1.SSS2) |
| LibriSpeech-Long | 连续真人有声书片段和参考转写，最长约 4 分钟。定位与匹配检查可使用官方参考词序及参考文本的标点。没有人评发音等级、人工音素边界或评审的停顿阈值。 | CC BY 4.0。用 Data Viewer 拉取少量连续实例即可，不需要下载 3 GB 全包。 [原发布](https://github.com/google-deepmind/librispeech-long) · [分卷镜像与处理配置](https://huggingface.co/datasets/ilyakam/librispeech-long) |
| UME-ERJ | 202 名日本学生朗读英语，NII 发布页列有英语母语教师的评分表，含发音、重音与韵律读稿。适合作为在其他母语和量表上的朗读验证候选。 | 免费、仅限研究，需向 NII 申请，官方试听音频没有附逐条评分。当前只记录许可与量表线索。 [NII 数据说明](https://research.nii.ac.jp/src/en/UME-ERJ.html) · [数据原论文](https://www.jstage.jst.go.jp/article/jmet/27/3/27_KJ00003905672/_article/-char/en) |
| AI Hub 韩国学习者英语语料 | 约 400 小时英语，论文区分专家给的发音准确度和韵律流利度，以及自动生成的逐音素错误标签。在能够取得真实人评字段时可做跨母语朗读验证。 | 门户数据体积大，下载需遵守申请与使用条件。未取得该语料，不用论文数字填补本机实测。 [学术论文](https://aclanthology.org/2024.lrec-main.334/) · [AI Hub 英语记录](https://www.aihub.or.kr/aihubdata/data/view.do?dataSetSn=71463) |

## 如何用公开标签验收

1. 从人工 TextGrid 固定目标音素、实际错误和起止区间。用 Pronunciada 1.3.0 FP16 的规范参考位置作一对一映射。原标注区分错误读音、不可判听、添加、删除，映射时保留原始类型。未匹配与合法口音差异单列，辅音和元音分别报分母。对齐成功率、按错误类型的 PPV/召回、词内区间误差和无输出率可用于诊断，二元音素标注无从估计绝对分数误差。因为固定引擎已经在上游见过该基准，阈值从现有项目设定冻结，保存召回与误报作跨语料核对。
2. 有连续人评时，先查看每个轴的评分定义、频数、人评跨度、评委一致性和缺标率。单独保留分歧、最差说话者误差和覆盖率。等权 MAE/PCC、按说话者聚类的区间和训练组均值基线在同一人群上比较。若要研究校准，只允许事先锁定的开发人群拟合轻量映射，再用按说话者隔离的校验或最终组验证。记录统计不确定性，不由最终结果回改门槛。
3. 长文章的目标是参考词序的可追踪性、音频窗口覆盖、跨句停顿、直评和分句耗时与内存。参考转写中的标点用于分句，时间来自项目实际识别结果。保存缺口、连续时长、窗口及其回原文位置。当前长语料缺乏专家全文量表，因此可以核对工程和回听证据，综合成绩独立验证暂缺。
4. 自动构造的替换、截断、噪声和停顿有确定的操作目标，可以验证有效性和提示流程。真人端到端验收检查麦克风、录音、转写、回听、重读和记录。两者均不提供缺失的独立人工评分轴。

## 本机连续朗读输入

只取 LibriSpeech-Long 发布镜像 `ilyakam/librispeech-long`、`librispeech_long` 配置、`test_clean` 分卷的所选行。调用 [Data Viewer 行 API](https://huggingface.co/docs/dataset-viewer/rows)，按样本 ID 对齐 `row.audio[0].src` 和带标点的 `row.text`，限制下载大小并验证 PCM16、16 kHz 单声道和实际时长。查看器 WAV 可采用流式长度标记。保存标准 WAV 时保留原始 PCM 采样，只重写长度。`local/data/pronunciation/public/librispeech-long/cases.json` 记录行位置、语料修订、原始及标准 WAV 的 SHA-256 与参考文本，可用同一 ID 复核。首次已取得下列样本。

| 数据 ID | 查看器行号 | 声音时长 | 空白分隔词数 | 用途 |
| --- | ---: | ---: | ---: | --- |
| `1089-134686-0003` | 3 | 73.40 秒 | 184 | 本机自然连续多句朗读输入 |
| `1221-135767-0003` | 24 | 85.24 秒 | 243 | 不同说话者的连续多句朗读输入 |

## L2-ARCTIC 人工音素标注小样本实测

从镜像修订 `cc02fd37197966e5de11ad737f7affd577c61992` 下载 6 名固定说话者的每人前 3 个按原档名排序的人工标注样例，覆盖阿拉伯语、印地语、普通话、西班牙语、韩语、越南语。通过 HTTP 字节范围按需读取 ZIP 中的原 WAV、人工 TextGrid 和原文，固定字节总计 6,875,035 字节。下载后由应用录音归一化入口转换为 16 kHz PCM；推理启动前核对 FP16 权重哈希，使用两条 CPU 线程和实验入口的离线网络限制。判定沿用 PR #22 的音素原生接受概率 `<0.5`，拿到结果后没有改阈值。[人工标注格式](https://psi.engr.tamu.edu/l2-arctic-corpus-docs/#manual-annotation) · [PR #22 阈值依据](pronunciada-evaluation.md)

| 指标 | 本机结果 |
| --- | ---: |
| 真实录音 / 说话者 / 上游质量弃权 | 18 / 6 / 1 |
| 人工目标音素 / 唯一规范配对 / 有效预测 | 509 / 486 / 471 |
| 人工正确 / 替换 / 删除（有效预测位置） | 397 / 66 / 8 |
| TP / FP / FN / TN | 1 / 1 / 73 / 396 |
| 精确率 / 召回率 / F1 | 0.500 / 0.014 / 0.026 |
| 原生概率 ROC AUC / AP | 0.674 / 0.377 |
| 连续原生分数 ROC AUC | 0.720 |
| 人工区间起点 / 终点平均绝对误差 | 43.35 / 35.83 ms（463 对） |

7 个增读音素没有规范目标位置，单列，不进入位置二分类。时间误差同样排除删除音素，并在有效配对中计算。原生连续分数有一定区分度，但固定接受概率阈值只提示了 74 处可判定人工错误中的 1 处。少量样本和重复读稿限制了外推，当前不能把这项检测用作默认发音纠错，也不能由这些二元标签校准公布的元音或辅音绝对分数。原始数据清单、逐音素结果和指标仅存 `local/`，本机可按下面的步骤复核。评测用的 `praatio` 和 `scikit-learn` 已在实验 Conda 环境核对。

```powershell
$env:PYTHONPATH = (Resolve-Path local/models/pronunciada/site).Path
python -B -m experiments.pronunciation.fetch_l2arctic_pilot
python -B -m experiments.pronunciation.pronunciada_l2arctic
```

第一步仅在需要重新准备文件时运行，结束时打印每位说话者的 3 条样本及下载字节数。第二步可以离线运行，写出 `manifest.json` 对应的 `predictions.jsonl` 和 `metrics.json`。原始人工标签保留正字、规范音素、误读类型和时间，首尾空格及标签大小写会规范化。下载或推理中断后优先查固定修订、校验原始文件是否齐全及 Conda 环境是否已启用。

## OpenEnded 人工等级一致性核对

按发布修订 `5be658d0b2f2f37e13b3b6bafca0ad9334a0f2a3` 取得 `human_test.csv` 和 `meta_data.csv`。验证 1,000 条人工跟踪条目、250 个匿名说话者 ID，三位评分者原表中的等级为 1–5。用三对评审员的二次加权 kappa 均值报告顺序等级的一致性。发布评分经历了分差复核，数据不能反推最初未经协商的独立标注方差。[原始 CSV](https://huggingface.co/datasets/yuwchen/OpenEnded/tree/5be658d0b2f2f37e13b3b6bafca0ad9334a0f2a3/openended_data/csv) · [人工标注流程](https://arxiv.org/html/2609.15666v1#S2.SS1.SSS2)

| 评分轴 | 三人完全一致 / 1,000 条 | 平均极差（1–5 等级） | 三对二次加权 kappa 均值 |
| --- | ---: | ---: | ---: |
| 混合准确度 | 421 | 0.579 | 0.621 |
| 流利度 | 432 | 0.568 | 0.731 |
| 韵律 | 444 | 0.556 | 0.640 |

三个轴的发布表中均无极差至少 2 的样本，与该项目处理大分差的公开流程吻合。本机快照、CSV 哈希和统计见 `local/data/pronunciation/public/openended/human_agreement.json`。这些结果描述现有标签质量，不能直接转写为模型性能或 SpeakAI 的正式门槛。

### 自由回答迁移探针

人工测试组按录音文件名的 SHA-256 升序选前 12 位不同的说话者，每人 1 条。用 HTTP 字节范围读取固定修订的 `wav.zip`，12 条音频共 407.4 秒。先在本机用 faster-whisper base.en 转写各自录音，再把同段的自动转写交给固定 Pronunciada FP16。这个取法允许对照语音排序，但参考词来自 ASR，任务属于自由回答。模型分数与专家 1–5 等级只做相关和秩相关比较，原始量表差异保留。12 条均有可用输出。[OpenEnded 固定修订](https://huggingface.co/datasets/yuwchen/OpenEnded/tree/5be658d0b2f2f37e13b3b6bafca0ad9334a0f2a3)

| 评分轴 | 有效条数 | PCC | SRCC | 按说话者重采样的 SRCC 95% 区间 |
| --- | ---: | ---: | ---: | --- |
| 流利度 | 12 | 0.483 | 0.418 | −0.212 至 0.945 |
| 韵律 | 12 | 0.614 | 0.578 | −0.077 至 0.934 |

两个区间均跨过零，估计不确定性大，朗读场景的外部效度仍待具备对应人评的公开语料。混合准确度涉及语法和词汇，未进行该轴的模型对照。`local/data/pronunciation/public/openended/pilot_manifest.json` 保存选样文件名、源修订、哈希及等级。在本机模型和清单就绪后，运行以下复算命令，得到 12 条真人录音的两轴统计。

```powershell
python -B -m experiments.pronunciation.pronunciada_openended local/data/pronunciation/public/openended/pilot_manifest.json local/reports/pronunciada/openended-transfer-verified.json
```
