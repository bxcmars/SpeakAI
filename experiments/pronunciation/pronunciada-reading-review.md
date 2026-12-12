# E031 朗读证据复查与独立说话者验证

2026-12-13，Windows 11 开发机，SpeakAI Conda Python 3.12.16。基线为 PR #25 的 `a7a5c5f6da791b5c68e4e395db3fc32d8aae965b`，验收代码为 `9ddfdb337688ff82653bba5c84c1b2c9a839c6d8`。

**结论**　P02 已能定位疑问范围，P03 可以逐项回听首读和重读。ASR 仍可能补词。独立说话者上音素错误检测的精确率降至 44.27%，误报多于命中。保留 Pronunciada 1.3.0 和原有门槛，学习参考默认关闭，未启用正式评分或逐音素纠错。未新增真人录音或人工分数。

## P02 为什么会把 fresh 当成已读

输入取自[六条实体麦克风验收](pronunciada-acceptance/README.md)。用户报告 P02 漏读 `fresh`。录音和原始转写均保留。下表中的置信度仅用于诊断识别行为。

| 实录 | Faster-Whisper 局部转写 | fresh 的 ASR 时间和概率 | 新报告 |
| --- | --- | --- | --- |
| P01 对照 | We packed the fresh fruit | 1.74–2.08 秒，0.992 | 保留词时间 |
| P02 首读 | We pack the fresh fruit | 2.04–2.62 秒，0.758 | 从可靠词时间移除，提供 1.10–3.52 秒上下文 |
| P03 第一句重读 | We pack the fresh fruit | 1.64–1.96 秒，0.986 | 关联 P02，显示重读转写已匹配 |

1. **转写**　Faster-Whisper 1.2.1、CTranslate2 4.9.1、base.en、CPU float32 四线程、英语、beam 5、温度 0，启用词时间，关闭 VAD 过滤和前文条件，不传原文提示。P02 全长约 10.61 秒。全段和五个独立裁切区间（0–5.40、1.10–4.10、1.15–3.52、1.25–4.70、1.92–3.52 秒）都输出了 fresh。仅取首句概率还升至 0.883。直接裁短和按置信度过滤都无法可靠解决该例。
2. **文本对齐**　原文的 packed 和识别的 pack the 允许两种等价编辑路径。两条路径都匹配了后面的 fresh。原逻辑据此保留词时间并跳过漏词提示。文本层没有独立证据证明该词被读出。
3. **时间与声学证据**　原生 Pronunciada 参考文本对齐仍给 fresh 分配 2.45–2.91 秒，未判漏读。独立的本机 HuBERT CTC 不输入参考词串。P02 在 ASR 词区间内缺少词典目标音，邻近元音也缺失，附近约 2.76 秒出现 SH 候选。P01、P03 在约 2.08、2.00 秒有 EH 候选。回听有近似音，无法仅凭这些差异判定完全漏读或准确划出词界。没有独立人工逐音素标注。
4. **分窗**　P02 的转写走整段路径。Pronunciada 的窗口选择发生在转写与原文对齐之后，无法解释原始 ASR 已出现的 fresh。错误来自转写结果与后续过度信任词界的组合。单条实录无法区分模型语言偏好、连读、发音变体等因素的贡献。

复查只覆盖歧义编辑之后、同句下一个词也能稳定定位的候选。已有词典和 HuBERT 在两侧都观察到音素，词时间内却没有目标音，且前后各 240 毫秒内也没有对应元音时，标为「疑似漏读或词时间偏移，需核听」。回放含左右文各最多 300 毫秒余量。该词退出可靠锚点，不直接增加漏词计数或扣分。缺模型、无词典条目、没有两侧证据、句末或无歧义的补词都可能漏检。这个规则由 P02 启发，P02 只能作回归样例。

## P03 关联与回放

旧库已保存正确的 `first_attempt_id`。旧对照只接收首读的疑似漏读，P02 没有这项，P03 的对应列表为空。现在按首读 ID、文章、版本、重读范围、词 ID 和字符起止位置对照疑似漏读、替换及时间疑点。转写引擎、评测版本不一致或缺可靠词时间时，重读不标为已匹配。旧报告按原始词序及本机 WAV 只读复查，不覆盖当年的验收结果。

- 旧库副本两次启动都能找回 P02→P03 和 P05→P06。P02 上下文及 P03 词回放逐字节符合原始采样裁切。读取前后原报告不变。原 `pronunciada_acceptance` 仍按历史落库内容计数。
- Edge 用旧 WAV 重新提交 P01–P04，首读疑点、重读页的首读与重读按钮均实际播放。P04 错配仍被拒，P02、P03 没有可显示的参考分。
- 失败复现使用程序剪去 P01、P02、P03 的目标区间（1.77–2.36、2.20–2.98、1.66–2.26 秒）。三条第一句中均转写为 pack(ed) **the** fruit，目标位置提示疑似替换。只比较第一句。剪切边界来自参考对齐，可能残留协同发音。

### 公开语料的程序剪词对照

按 TextGrid 词界，从每句中选离文本中点最近、原文和标注各唯一、长度至少四字符的内部词。先定目标，再对原音及去除此区间的音频分别运行同一套 ASR 和对齐。剪切的拼接痕迹、词界误差与自然漏读有差别。以下结果只描述目标词位置。

| 样本 | 疑似漏读 | 疑似替换 | 无法唯一定位 | 仍稳定匹配 | 新时间疑点 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全部 108 条剪词 | 30 | 20 | 58 | 0 | 0 |
| 剪前目标稳定匹配的 101 条 | 29 | 19 | 53 | 0 | 0 |

原始 108 条中 8 条触发候选复核，无新增提示。没有独立的自然漏词真值，不能估计新规则真实误报率。剪词组也没有重现 fresh 被补出的模式，不能据此声称新复查提高了自然漏读召回率。

## 音素错误检测能否泛化

复用 [L2-ARCTIC 发布方的人工标注与许可](https://psi.engr.tamu.edu/l2-arctic-corpus/)（CC BY-NC 4.0，课程研究），从 [v5.0 镜像](https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/tree/cc02fd37197966e5de11ad737f7affd577c61992) 按需读取 ZIP 成员。排除原六位说话者和原三条读稿，每位新说话者选按文件名排序的前六份人工标注，实际为 a0007、a0008、a0010、a0011、a0013、a0018。核对文件摘要、规范化文本、PCM 和原开发策略。18 人共 108 条，推理累计 11.27 秒，无整条弃权。

沿用[上一轮开发组冻结的规则](pronunciada-phone-diagnosis.md)，连续原生音素分数 ≤ 0.8883210098362286 判为错误。没有在新组找阈值。原生概率小于 0.5 的规则另列对照。

| 规则和样本 | 命中 | 误报 | 漏报 | 召回率 | 精确率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PR #25 冻结规则，原 3 人留出 | 14 | 8 | 31 | 31.11% | 63.64% |
| 同规则，新 18 人 | 116 | 146 | 252 | 31.52% | 44.27% |
| 原生概率，新 18 人 | 11 | 9 | 357 | 2.99% | 55.00% |

- 3,473 个规范目标中 3,258 个唯一配对，含 368 个人工错误。全体人工错误 373 个，把 5 个未配对错误算作未检出时召回率为 31.10%。人工增读另列，不混入规范目标。冻结规则真阴性 2,744，F1 为 0.3683，平均精确率 AP 为 0.3558。
- 以说话者为单位有放回抽样 10,000 次，种子 20261213。合并计数的 95% 百分位区间为召回率 24.01%–38.92%，精确率 34.03%–53.62%。逐人等权平均分别为 31.31%、40.47%。TNI 有 0 次命中、4 次误报、9 次漏报。原小样本的精确率未复现。
- 替换命中 95/310，删除命中 21/58。368 个配对错误中 235 个原生分数 ≥ 0.90，59 个 ≥ 0.99。17 个替换的模型时间区间与人标无交集。主要困难是高分错误与正确音素的分布重叠，另有局部定位误差。单改阈值不能消除这种混淆。
- 这批数据同时改变说话者和读稿，六条读稿在组内重复。区间未包含换语料或换读稿的不确定性。说话者对 SpeakAI 开发组独立，[上游曾使用这套语料做评测](pronunciada-public-validation.md)。这批结果不能作为正式上线的独立盲测。下一步优先核听高分错音和低分正确音，分开核对时间错位、目标音素映射和模型判别，再用其他现成人评语料验证。

## 长文覆盖率与证据边界

使用相同 WAV、原文版本和保存的 ASR 词序。先按新口径重算 PR #25 的原始窗口，然后运行新版分窗。[原报告](pronunciada-product-review.md)统计通过窗口中的全部词，包含被模型标记为遗漏的词。例如 P05 的 checked 和 arrived。直接比较旧显示值会混合口径变化与分窗变化。

| 输入 | 旧显示词数 | 旧窗口逐词复算 | 新窗口逐词复算 | 合格窗口 / 全部目标窗口 | 本轮分窗推理 |
| --- | ---: | ---: | ---: | ---: | ---: |
| P05，84.58 秒 | 128 | 126/148 | 129/148（87.16%） | 11/23 | 1.91 秒 |
| LibriSpeech-Long 1089-134686-0003 | 179 | 176/184 | 182/184（98.91%） | 11/12 | 2.01 秒 |
| LibriSpeech-Long 1221-135767-0003 | 236 | 231/243 | 235/243（96.71%） | 13/18 | 2.30 秒 |
| 合计 | 543 | 533/575（92.70%） | 546/575（94.96%） | 35/53 | |

首次独立复跑耗时不含模型加载。与剪词回归并行的第二轮为 2.42、2.44、2.86 秒，词数一致。两轮窗口内推理均成功，音频区间零交叠。第三条比旧界面少显示一词，同标准多覆盖四词。总覆盖仍缺 29 词。三条均无整篇独立人工评分，覆盖率只衡量有证据的范围。

- 原文和 ASR 词序必须连续，不能跨越编辑或重叠。短残片允许并入邻窗，两侧均已成窗时只在原始词时间相接处合并。长句切分优先考虑标点和时间间隔。上限保持每窗 32 词、18 秒，最多 30 个片段窗口。
- 检查录音质量、词序、原生词标签和时间。排除遗漏、缺词分、无区间或无有效音素帧的词。通过窗口中有证据词至少占 75%，有效音素至少 8 个且达到预期音素数的 60%。分母保留全文所有原文词，覆盖只数通过检查的词。
- 学习参考按有效音素数加权汇总原生词分，避免直接使用可能含遗漏词的整窗分。新方法 `covered_article_words_native_v2` 仅用于已覆盖部分，未经整体人评校准。仍要求至少三窗且覆盖至少 70%。旧 v1/v2 文章回执保留，不能套用 v3 证据口径。
- 短句仅限完整句、5–20 词、0.8–15 秒，逐词核对时间、内容和有效音素。接口校验录音、范围、父记录和模型，按原生行复算 v3 回执。缺依据、错范围或超出校准支持范围时不出分。
- 页面只展示对应范围的学习参考发音准确度。正式分要求校准版本、范围、逐维验证状态和独立人评依据。综合分单列，不充当雷达轴。历史成绩只比较同一正式整篇评分体系。正式维度启用数仍为 0。

## Windows 实测与复现

仓库根目录使用同一 SpeakAI 环境。模型来源、许可沿用[固定版本与权重审计](pronunciada-evaluation.md)、[转写实验](../asr/README.md)和[本机声学实验](README.md)。本次在指定空目录验证了准备脚本自动取得两个 wheel 和 ZIPA FP16 权重。既有 TTS、ASR、HuBERT 和词典直接复用。

```powershell
conda activate SpeakAI
python -B -m experiments.pronunciation.prepare_pronunciada --cache local/cache/E031-install
python -B -m experiments.pronunciation.prepare_pronunciada --cache local/cache/E031-install --verify-only
python -B -m pip check
```

三个文件均通过 SHA-256，版本为 Pronunciada 1.3.0 和 kaldi-native-fbank 1.23.3。临时缺失和截断文件分别触发 FileNotFoundError 和 ValueError，校验未发起下载。推理使用 CPU 两线程，Pronunciada 子进程阻断 Python 网络连接与域名解析，模型从缓存加载。本机使用回环服务，未物理断网，未在第二台电脑验收。按本期安排，模型通过发布审查后再开展跨机复现。

**公开数据与长文。** 下载目标为 `local/data/pronunciation/public/l2-arctic-holdout`。复算需要保留 PR #25 的 pilot、冻结策略和预测记录。长文输入依赖本机 E029 录音库和两条[公开长文基准](pronunciada-public-validation.md)。输出采用新目录，已有一次性回执直接读取，避免覆盖。

```powershell
python -B -m experiments.pronunciation.fetch_l2arctic_pilot --holdout
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONPATH = (Resolve-Path local/models/pronunciada/site).Path
python -B -m experiments.pronunciation.pronunciada_l2arctic --input local/data/pronunciation/public/l2-arctic-holdout
python -B -m experiments.pronunciation.pronunciada_holdout
python -B -m experiments.pronunciation.omission_controls
Remove-Item Env:PYTHONPATH
python -B -m experiments.pronunciation.pronunciada_replay local/reports/pronunciada/E031-audit --cache local/cache/E031-install --baseline local/reports/pronunciada/E031-base
```

`--baseline` 读取 PR #25 同一批输入调用 `server.pronunciada_shadow.evaluate` 保存的三份原始 JSON，文件名为表中样例 ID 加 `.json`。没有旧回执时省略该参数可单独核对新版。重新运行 L2 统计前检查 `local/reports/pronunciada/holdout-v1.json`，剪词记录在语料目录的 `omission-controls-v1.json`。

**常规入口。** 在已准备本机样本的 PowerShell 中运行。Edge 用既有 WAV 模拟麦克风和上传，不要求用户补录。验收清单由 `python -B -m experiments.pronunciation.pronunciada_acceptance` 产生，保存为 UTF-8 JSON。

```powershell
python -B -m unittest discover -s tests -p 'test_*.py'
node --test --test-isolation=none tests/test_frontend.mjs tests/test_acoustic.mjs tests/test_browser_recording.mjs
$env:HF_HUB_OFFLINE = '1'
$env:SPEAKAI_PRONUNCIADA_REFERENCE = '1'
$env:SPEAKAI_PRONUNCIADA_CACHE = (Resolve-Path local/cache/E031-install).Path
$env:SPEAKAI_ACCEPTANCE_CASES = (Resolve-Path local/reports/pronunciada/product-six-microphones.json).Path
$p05 = (Get-Content $env:SPEAKAI_ACCEPTANCE_CASES -Raw | ConvertFrom-Json).cases.P05.attempt_id
$env:SPEAKAI_ACCEPTANCE_LONG_WAV = (Resolve-Path "local/audio/attempts/$p05/reading.wav").Path
$shell = (Get-Process -Id $PID).Path
$edge = 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'
node tests/verify_frontend.mjs $shell $edge local/audio/asr/runs/20261203T161208128593Z/R02.wav local/audio/recorded-retry-review-20261204T175239922752Z/R08-reading.wav local/data/pronunciation/speechocean762-scoring.json
```

- Python 173/173，Node 22/22。Edge 159.0.4402.55 在开发机通过文章导入、示范音、录音、重练、原声回听、重启和历史记录检查。文章库、训练、记录共 12 个布局加 P05 两个布局均无横向溢出。实际 P05 页面返回 129/148。SpeechOcean762 的 000010011 证据不足，013090179 仅显示短句参考，没有正式分或雷达。
- 在独立数据目录的本机测试服务运行 `pronunciada_robustness._run_manifest`，复用 `local/reports/pronunciada/robustness-input-v2/manifest.json`。16/16 个预设行为通过，包括静音与无效格式返回 422、错配和噪声拒评、公开正例进入影子候选。完整对照 intact 也因转写差异和定位不足拒评，说明仍有误拒，不能将通过数解释为识别准确率。
- 浏览器原图、日志、核验清单及旧库复查留在本机 `local/evidence/E031-*`。原音、模型、标注、数据库和逐条私有回执均不随 PR 分发。
