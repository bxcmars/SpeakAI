# 本机服务

日常使用固定项目目录里的 SpeakAI.cmd。开发者在干净的已验收提交中使用 SpeakAI 环境执行以下命令，参数填写正式项目根目录。它将已提交的应用文件复制到该项目 local/releases 下，更新 local/runtime/current.txt 并重启 8765。启动失败时恢复原版本指针。不得把实验分支直接作为日常入口。

```powershell
python -B -m scripts.activate_local D:\Homework\SpeakAI
```

## Windows 本机离线包

1. 在本机 PowerShell 运行 `Get-FileHash -Algorithm SHA256 .\SpeakAI-Windows-x64.zip`，与随包提供的 `.zip.sha256` 对照。校验一致后，把整个压缩包解压到有写入权限的短路径。避免覆盖旧目录，练习数据保存在解压目录的 `local` 下。
2. 双击 `Check.cmd`。先校验运行时和模型文件，再用临时数据库及合成短句检查示范、转写、首读重读关联、音素证据和 Pronunciada 离线推理。末行应有 `PASS`。若提示文件缺失或 SHA-256 不符，请从已校验的原包重新解压。自检不会将合成录音写入学习记录，也不能替代真人麦克风验收。
3. 双击 `Start.cmd` 打开本机训练页。如浏览器没有自动打开，请访问 `http://127.0.0.1:8765/app/`。使用 Stop.cmd 停止或 Restart.cmd 重启。端口占用时请先检查原服务。
4. 用 Edge 允许麦克风，保存一篇单句文章，听示范、首读并按需获取学习参考，再重读同一句。确认记录可重新打开，播放时能听到两次原声。没有参考分时查看页面说明。

### 在开发机离线构建

在 Windows x64 的 SpeakAI Conda 环境中使用 Python 3.12。模型清单见 `scripts/windows-models.json`。提前按 `scripts/windows-requirements.txt` 准备匹配哈希的 Windows 轮包，并把 `scripts/windows-reference.txt` 中两份原始轮包放在 `local/models/pronunciada/downloads`。下列命令只从本机取文件。

```powershell
python -B -m scripts.build_windows --wheels local/cache/E034/windows-wheels
```

检查 `local/dist` 中的 ZIP 和 SHA-256。包内有 Python 运行时、应用、固定模型及词典，排除个人文章、录音、数据库、实验目录和开发机校准文件。仅限本机开发验收，勿上传到 PR 或公开分发。对外分发前需另行审查运行时、权重和词典的再分发许可。内部清单用于排查传输损坏，不能证明发布者身份。

## Windows 本机启动

在项目根目录的 PowerShell 中使用已准备好的 `SpeakAI` 环境。

```powershell
conda activate SpeakAI
.\scripts\start-local.ps1
```

启动日志应显示 `http://127.0.0.1:8765`。打开另一个 PowerShell，执行下面的命令。返回 `status = ok` 表示服务就绪。

```powershell
Invoke-RestMethod 'http://127.0.0.1:8765/api/health'
```

双击 SpeakAI.cmd，选择 1 启动并打开、2 停止、3 重启、4 查看状态。也可执行 SpeakAI.cmd start、stop、restart 或 status。固定使用项目 local 下的 db/speakai.sqlite3、audio 和 models。重复启动复用现有服务，端口冲突时拒绝切换。日志位于 local/runtime/server.log。

## 正式网页

启动后，用 Edge 打开 [SpeakAI](http://127.0.0.1:8765/)，根地址会自动跳转到正式网页。网页由同一个本机服务直接提供，打开后可以在「朗读训练」「文章库」「学习记录」之间切换。前端文件在 `web/app/`，运行时使用浏览器原生模块，无需安装 npm 包或执行单独的构建。原来的[录音验收页](http://127.0.0.1:8765/recording-check/)可继续用来对照测试。

1. **文章库。** 点击「导入文章」，选择 UTF-8 TXT、DOCX 或文本型 PDF 后提取并校对，也可以直接粘贴正文。再次编辑会保存为新版本，旧报告继续使用录音当时的原文。卡片右上角的「删除文章」将文章移入「已删除」，点击「恢复文章」即可重新练习。已保存的录音和报告仍可从「学习记录」访问。收藏保存在当前浏览器和端口的站点数据中。
2. **朗读训练。** 选择美式或英式示范，以及句段、段落、全文或单词。段落和全文会逐句续播，可以直接切换到其中一句。录完先试听，再提交评测。报告按转写对齐提示疑似漏读、替换、重复和增读。点击提示的播放图标核对对应原声，点击「重读所在句」录制关联到首读的重读。麦克风无法读取时，先检查 Edge 地址栏权限和 Windows「系统 → 声音 → 输入」。
3. **发音分析。** 提交录音后，在报告中点击「分析发音证据」。展开「可回听的音素」可核对模型候选、词典目标和原声位置。要查看短句评分，从首读报告的「重读范围」选择「完整句」，重读并提交后再分析发音。整篇首读和完整句重读分别使用各自的本机校准。当前录音至少有三个经验证的有效能力维度时，页面会绘制雷达图。综合得分单独列出。模型目录和校准命令见[音素实验说明](../experiments/pronunciation/README.md#speechocean762-短句评分)。
4. **学习记录。** 点击「专项训练」查看所选文章版本的优先重读句段，以及识别词速、疑似朗读问题和停顿的变化。重读使用相同的识别设置时，建议会随新录音更新。所选指标至少要有两次同口径测量才绘图。发音分数趋势要求使用同一份校准。仍可从练习列表打开任意首读和关联重读。

在 Edge 播放示范时，正文会按这份示范音的词时间高亮。暂停会定格当前词，拖动进度条会更新对应位置，变速时继续跟随音频。首次播放某个句段时，本机会分析示范音并缓存结果。对齐仍在进行时可先听示范，词时间可用后会开始逐词高亮。词时间无法确认时，保留句段高亮。

跟读与独立朗读用于切换练习时是否显示示范控制，历史按服务实际保存的整篇首读和句段重读组织。整篇首读最多评测 500 个词或数字。正文较长时，可从文章库选取所需部分并导入为多篇短文。

### 前端验收

在项目根目录执行以下命令。浏览器端到端验收使用现有 WAV 样本和本机模型，在 `local/cache/app/frontend-*` 中创建独立数据库，并保存截图与 `acceptance.json`。请将占位路径换成已准备的本机文件。

```powershell
conda activate SpeakAI
node --test --test-isolation=none tests/test_frontend.mjs tests/test_browser_recording.mjs
python -B -m unittest discover -s tests
node tests/verify_frontend.mjs (Get-Process -Id $PID).Path '<Edge 可执行文件>' '<R02 WAV>' '<R08 WAV>'
```

## 更换本机语音模型

默认语音识别使用 faster-whisper。已有 whisper.cpp Windows CPU CLI 和对应 GGML 权重时，在启动服务的 PowerShell 中切换。服务重启后，新的录音报告会标出实际使用的引擎与模型。

```powershell
conda activate SpeakAI
$env:SPEAKAI_ASR_ENGINE = 'whisper.cpp'
.\scripts\start-local.ps1
```

可在启动前用以下环境变量指定已经准备好的本机文件。相对路径按项目根目录解释。建议将一份新权重放在独立目录，再修改路径并重启。

| 变量 | 含义与默认值 |
| --- | --- |
| `SPEAKAI_ASR_ENGINE` | `faster-whisper` 或 `whisper.cpp` |
| `SPEAKAI_ASR_MODEL` | faster-whisper 使用 CTranslate2 模型目录 `local/models/asr/faster-whisper-base.en`，含权重、配置、tokenizer 和词表。whisper.cpp 使用 `local/models/asr/ggml-base.en.bin` |
| `SPEAKAI_ASR_CLI` | whisper.cpp 的 CLI，默认为 `local/tools/asr/b5907/Release/whisper-cli.exe`。随发行包提供的 DLL 保持在原目录 |
| `SPEAKAI_KOKORO_DIR` | Kokoro ONNX 权重和音色文件目录，默认为 `local/models/tts/kokoro` |

切回 faster-whisper 时，先停止当前服务。在原来的 PowerShell 中执行下面的命令，再启动服务。下一份新录音应显示 `faster-whisper / base.en`。

```powershell
$env:SPEAKAI_ASR_ENGINE = 'faster-whisper'
$env:SPEAKAI_ASR_MODEL = $null
.\scripts\start-local.ps1
```

ASR、示范音和停顿分析分别由 `server/speech.py` 组合。ASR 输入为 16 kHz 单声道 PCM WAV，输出转写、可选词时间和模型标识。词时间统一用秒，缺乏可靠位置时保留转写及整段回放。示范音提供可播放的 WAV，音色和权重变动会更新缓存标识。停顿分析读取同一 PCM 和可用词锚点。音素分析使用本机 HuBERT ONNX、MFA 英语词典和已有的可靠词时间，原声片段从同一 PCM 截取。

浏览器能比较首读疑似漏读和重练的识别状态。跨模型重练会标出识别模型变更，避免把转写差异直接解读为朗读变化。比较方案时，在相同人工参考和同一 PCM 下分别查看识别错误率、可用词时间覆盖率和处理时间。发音诊断走独立人工标注与误报验证。

云端增强属于可选的未来接入方案。若采用云端，使用同一输入输出约定及验收样例，发送录音前由用户授权，凭证只从后端本机配置读取。

使用已有 R02、R08 复跑 Windows 端到端换模。脚本在隔离数据库中依次使用两套本机 ASR，复核旧报告、原声、重读关联和示范缓存。

```powershell
$shell = (Get-Process -Id $PID).Path
python -B tests/verify_model_switch.py $shell
```

## Pronunciada 影子评测与学习参考

在 Windows 的 `SpeakAI` Python 3.12 环境使用固定 Pronunciada 1.3.0、ZIPA FP16 与 CPU 两线程。已有 PR #22 缓存可直接使用。安装命令只为本机影子子进程准备独立包目录，检查 wheel 和权重的 SHA-256。

```powershell
conda activate SpeakAI
python -B -m experiments.pronunciation.prepare_pronunciada --verify-only
```

缓存缺失时，用下面的命令从固定来源下载和安装到 `local/models/pronunciada`。也可将已准备好的缓存拷贝到另一台 Windows 电脑。缓存完整时日常评分可离线运行。 [模型来源与许可证](../experiments/pronunciation/pronunciada-evaluation.md#数据来源和版本)

```powershell
python -B -m experiments.pronunciation.prepare_pronunciada
$env:SPEAKAI_PRONUNCIADA_SHADOW = '1'
.\scripts\start-local.ps1
```

如果服务使用了另一个 `SPEAKAI_LOCAL_DIR`，可把 `SPEAKAI_PRONUNCIADA_CACHE` 设到已有模型缓存的绝对路径。录音保存后，在该服务数据目录的 `reports/pronunciada/shadow/<录音ID>.json` 检查回执。`queued` 表示已排队，服务重启会重新读取本数据库中仍排队的记录。`complete` 表示已生成模型结果，`scoring` 还会列出单次录音的可用性和原因。`skipped` 或 `failed` 提供跳过或失败原因。通过质量检查的数值仍是影子结果。正式报告与学习记录使用现有评分和回退。

默认在「朗读训练 → 发音分析」点击「获取学习参考」才分析当前录音。单句文章的首次朗读可以使用完整短句参考，首读身份和重读关联保持不变。按需回执保存在 `reports/pronunciada/practice`。点开可回听音素下的跟练入口，可听目标词示范并重读整句。「学习记录 → 专项训练」可直接核听有疑问的句段，在当前浏览器跳过或恢复建议。时间有疑问的词只提示核听。

设为 `SPEAKAI_PRONUNCIADA_REFERENCE=0` 可关闭学习参考。仅开启影子模式时，网页不会显示影子回执。开发者如需沿用提交录音后自动评测的模式，可使用以下设置。

```powershell
$env:SPEAKAI_PRONUNCIADA_REFERENCE = '1'
.\scripts\start-local.ps1
```

完整短句限 5–20 词及 0.8–15 秒，每个目标词都需有有效音素。文章使用连续词界划分互不重叠的窗口，逐词剔除原生漏词、缺时间或无有效音素的词，再以有效音素数加权汇总词分。至少三个合格窗口、覆盖至少 70% 的原文词时才显示已覆盖部分的学习参考。v3 回执保存起止采样、词索引、跨句停顿和耗时，接口从原始结果复算核对。v1、v2 文章回执保留在本机，需重新提交录音生成新分窗。学习参考不进入正式成绩、综合分、雷达或历史成绩。

首读报告和同一版本的重读报告可分别回听疑似漏读、替换以及词时间有疑问的片段。遇到存在多条等价对齐路径的相邻转写，服务会按需用本机 HuBERT 和词典复核。缺少模型时保留转写，日志中查找 `Independent anchor review unavailable`。旧库读取时按原录音和已保存的转写临时复查，不重写历史报告。[六条真人录音](../experiments/pronunciation/pronunciada-acceptance/README.md) · [本轮复现与限制](../experiments/pronunciation/pronunciada-reading-review.md)

## 保存后重启验收

在第二个 PowerShell 保存两句样例，随后改一个词生成新版本。

```powershell
$api = 'http://127.0.0.1:8765/api'
$body = 'I usually read aloud after class. It helps me notice the words I miss.'
$first = Invoke-RestMethod "$api/articles" -Method Post -ContentType 'application/json; charset=utf-8' -Body (@{title='Reading'; body=$body} | ConvertTo-Json)
$article = "$api/articles/$($first.article_id)"
$second = Invoke-RestMethod "$article/versions" -Method Post -ContentType 'application/json; charset=utf-8' -Body (@{title='Reading after school'; body=$body.Replace('class','school')} | ConvertTo-Json)
```

回到启动窗口用 Ctrl+C 停止服务，再运行同一个启动命令。第二个窗口中的地址仍可用。

```powershell
Invoke-RestMethod $article
Invoke-RestMethod "${article}?version_id=$($first.version_id)"
```

第一条应显示 `school` 和版本 2，第二条应显示原来的 `class` 和版本 1。两次响应都包含段落、句子和单词的字符区间。

## 导入文件并校对

1. 打开录音验收页，在「导入文件」里选择 UTF-8 TXT、DOCX 或有可选文字的 PDF，再点「提取正文」。文件名会填入标题，提取结果会出现在正文框。
2. 校对标题和正文，再点「保存文章」。保存后，下方会出现对应的朗读内容和句段示范。点「取消导入」可回到原编辑内容和朗读记录。
3. 含图像或空白页的混合 PDF 会列出没有提取到文字的页码。纯扫描件可先转成可复制文字，再粘贴到正文框。复杂分栏和表格建议校对文字顺序。

单个文件最多 10 MiB，PDF 最多 100 页，正文最多 20 万字符。整篇首读上限为 500 词或数字，长文可分成多篇练习。文本型 PDF 使用 `requirements.txt` 固定的 pypdf 7.2.0，在本机提取。 [pypdf 版本与许可](https://pypi.org/project/pypdf/7.2.0/)

从 PowerShell 调用同一预览入口时，将示例路径换成实际文件。响应的 `text` 可传给文章保存接口，混合 PDF 的 `skipped_pages` 会列出未提取到文字的页。

```powershell
$api = 'http://127.0.0.1:8765/api'
curl.exe --fail -F 'file=@D:/path/to/article.txt' "$api/imports"
```

自动验收会在临时目录创建独立数据库，通过 Uvicorn 实际启动并重启服务。

```powershell
python -B -m unittest discover -s tests -p 'test_article*.py'
```

## 按句播放示范音

本机 `SpeakAI` 环境使用 `requirements.txt` 中的 Kokoro ONNX。确认项目下的 `local/models/tts/kokoro/` 已有 `kokoro-v1.0.onnx` 和 `voices-v1.0.bin`。服务按需在 CPU 加载本机文件。示范提供美式 `af_heart` 和英式 `bf_emma`，初始为美式和 `1.0×`。首次生成后将 WAV 缓存在 `local/audio/demo/`。统一入口始终使用项目的 local 目录，测试数据由独立验收脚本指定。

先按本页的 Windows 启动步骤运行服务，再在第二个 PowerShell 中保存短文并选出首句。

```powershell
$api = 'http://127.0.0.1:8765/api'
$text = 'I usually read aloud after class. It helps me notice the words I miss.'
$reading = Invoke-RestMethod "$api/articles" -Method Post -ContentType 'application/json; charset=utf-8' -Body (@{title='Reading demo'; body=$text} | ConvertTo-Json)
$sentence = $reading.segments | Where-Object kind -eq 'sentence' | Select-Object -First 1
$demo = "$api/articles/$($reading.article_id)/versions/$($reading.version_id)/sentences/$($sentence.id)/demo"
Start-Process $demo
```

浏览器应显示音频播放器。按播放，核听 `I usually read aloud after class.` 是否读全以及 `aloud` 是否清楚。刷新页面或重启服务后可打开同一地址。编辑文章会生成新版本，旧地址仍对应旧句。遇到 `503` 时检查服务提示的模型位置和 `SpeakAI` 环境，遇到 `500` 时查看启动窗口的日志。

运行 `python -B -m unittest discover -s tests` 可验证文章库、音频接口、版本归属和缓存。

## 上传首读并回听疑似漏词

在已准备的 `SpeakAI` 环境启动服务。转写读取 `local/models/asr/faster-whisper-base.en/` 下已有的 `model.bin`、`config.json`、`tokenizer.json` 和 `vocabulary.txt`。首读支持 WAV、M4A、WebM、Ogg 单音轨录音，每份最多 120 秒、25 MiB。

在 Windows「录音机」读两句话。测试漏读时只略过第一句的 `aloud`，第二句照读。先在录音机回听，确认 `read after` 和第二句完整，再保存录音。已有 R02 时可复用它。

```powershell
$api = 'http://127.0.0.1:8765/api'
$text = 'I usually read aloud after class. It helps me notice the words I miss.'
$reading = Invoke-RestMethod "$api/articles" -Method Post -ContentType 'application/json; charset=utf-8' -Body (@{title='First reading'; body=$text} | ConvertTo-Json)
$recording = 'D:/Homework/SpeakAI/local/audio/asr/input/R02.m4a'
$answer = curl.exe --fail-with-body -sS -F "article_id=$($reading.article_id)" -F "version_id=$($reading.version_id)" -F "file=@$recording" "$api/attempts"
if ($LASTEXITCODE -eq 0) { $attempt = $answer | ConvertFrom-Json } else { $answer }
```

将 `$recording` 换成你的录音路径。提交成功后，下面的命令显示实际转写和疑似漏词，并打开对应原录音片段。

```powershell
$attempt.transcript
$aloud = $attempt.findings | Where-Object expected -eq 'aloud' | Select-Object -First 1
$aloud.context
if ($aloud.audio_url) { Start-Process "http://127.0.0.1:8765$($aloud.audio_url)" }
```

R02 的 `aloud` 应标记为疑似漏读，回放应包含 `read after`。如果提示缺少音频或模型，先检查录音能否播放、`SpeakAI` 环境是否激活，以及响应里的文件路径。遇到转写差异时，用 `$attempt.audio_url` 播完整录音，按同一音频的秒数判断。报告记录文本对齐和回听依据。重启后，用 `$attempt.attempt_id` 查询 `GET /api/attempts/{id}`，原始录音和用于回放的 PCM 都保存在 `local/audio/attempts/`。

## 重读原文句段并对照首读

重读范围取自原版文章，由中英文标点划分。逗号、分号、冒号、顿号、破折号等都可以分隔句段，词内的撇号、连字符和小数点保留。沿用上节 PowerShell 中的 `$attempt` 和 `$aloud`。在 Windows「录音机」读完整的目标句段 **I usually read aloud after class.**，回听确认首尾完整后保存。把 `$retryFile` 换成这份录音的实际路径。

```powershell
$retryFile = 'D:/path/to/first-sentence-retry.m4a'
$articleUrl = "$api/articles/$($attempt.article_id)"
$original = Invoke-RestMethod "${articleUrl}?version_id=$($attempt.version_id)"
$segment = $original.retry_segments | Where-Object { $_.start -le $aloud.start_offset -and $aloud.end_offset -le $_.end } | Select-Object -First 1
$retryUrl = "$api/attempts/$($attempt.attempt_id)/retries"
$answer = curl.exe --fail-with-body -sS -F "file=@$retryFile" "${retryUrl}?retry_segment_id=$($segment.id)"
if ($LASTEXITCODE -eq 0) { $retry = $answer | ConvertFrom-Json } else { $answer }
```

重读成功时会返回新的 `attempt_id`，`first_attempt_id` 指向之前的首读。`sentence_text` 显示完整的重读句段。直接选择原文句段时，可将 `$segment` 设为 `$original.retry_segments` 中对应的项，例如第一段 `$original.retry_segments[0]`。查看 `aloud` 对照，并分别播放首读和重读。

```powershell
$retry.comparison | Format-List
Start-Process "http://127.0.0.1:8765$($retry.first_audio_url)"
Start-Process "http://127.0.0.1:8765$($retry.audio_url)"
```

`matched` 表示重练转写和原词匹配，`suspected_omission` 表示仍疑似漏读，`unconfirmed` 表示转写差异使该词无法确认。首读范围是整篇，重练只评所选句子。重启服务后执行 `Invoke-RestMethod $retryUrl` 可重新找到每条重练的记录和回放地址。提交新录音时仍用同一个首读地址。

## 浏览器录音验收

在 PowerShell 激活已有 `SpeakAI` 环境并运行 `.\scripts\start-local.ps1`。用 Edge 或 Chrome 打开 `http://127.0.0.1:8765/recording-check/`。这里提供浏览器录音的验收控件，正式界面按用户模板设计。

1. 保存页面预填的两句短文，或从「已有文章」打开一篇同样的短文。播放第一句示范，再点击「开始录音」。浏览器首次提示时允许麦克风。
2. 首读时第一句故意漏掉 `aloud`，第二句照读。点击「停止」后先试听，再点击「提交录音」。如果转写把目标词标为疑似漏读，可以直接播放该词的相邻原音。
3. 在「选择要重读的句子」里选第一句并点「重读所选句子」，或在 `aloud` 提示旁点「重读所在句」。看清「重读目标句子」显示的完整内容，整句读完再试听和提交。页面应显示「已保存重读录音和报告」。
4. 保留重读页地址。刷新页面或重启本机服务后打开该地址，应能恢复同一个重读目标，并播放首读、漏词片段和重读录音。想主动开始新的整篇首读时，可点「切换到整篇首读」。

录音开始时会暂停页面播放器。停止录音后，预览留在当前浏览器，按「提交录音」才保存到本机服务。麦克风授权失败时检查浏览器地址栏的站点权限。已保存后仍可用原地址查询，保留两轮各自的文章范围。

自动验收使用 Chromium 的文件模拟麦克风。激活 `SpeakAI` 后，将下面两个 WAV 路径换成项目中用于首读和重练的样本，再运行。结果记录在本机 `local/cache/app/browser-recording-*` 下。[Chromium 模拟录音参数](https://chromium.googlesource.com/chromium/src.git/+/refs/heads/main/media/base/media_switches.cc)

```powershell
$shell = (Get-Process -Id $PID).Path
$browser = 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'
node tests/verify_browser_recording.mjs $shell $browser 'D:/path/to/first-reading.wav' 'D:/path/to/retry.wav'
```

## 查看停顿并回听原声

用浏览器验收页提交首读或重读。报告在完整录音下方显示已检测到的内部停顿，列出起点、终点和时长。「句间停顿」由相邻的原文句子定位。「停顿」表示该处有可回听的间隙，词级时间不足以判断它在句内还是句间。

点击停顿下方的播放按钮，听停顿前后的音节。默认检测门槛是 `0.350` 秒，回放在两侧各留 `0.350` 秒，并可扩展至原文匹配词的邻近音节。回放逐采样取自应用保存的同一份原录音。用已有 R02 或 R06 真人音频复现时，可以听 `class` 结束到 `It` 开始的过渡。语音检测、停顿和词级转写提示分开记录。

在 `SpeakAI` 环境用 R02、R06 和已有停顿标注复跑 Windows 验收。测试会启动独立本机服务，并检查报告、边界和重启后的回放。带 `$edge` 参数会检查网页也显示同一个停顿。

```powershell
$shell = (Get-Process -Id $PID).Path
$edge = 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'
python -B tests/verify_pause_feedback.py $shell $edge
```

## 跟随录音高亮原文

1. 在录音验收页提交首读或整句重读，在「朗读记录」里播放对应的完整录音。下方原文会随播放时钟高亮有词时间的词，拖动进度后也会更新。
2. 点击有按钮的词语可听它附近的原声，播放器出现在原文下方。原声按既有词时间向两侧各留最多 `0.60` 秒，截取范围受录音首尾限制。
3. 缺少可用词时间时，相关文字仍正常显示，整段录音仍可播放。遇到重复词造成多个等价对齐时，相关位置按缺少词时间处理。旧报告也能继续播放。重读按钮仍进入原文中按标点划分的整段。

词时间是本机转写和原文对齐得出的估计。R02 的人工标注中，`read` 为 `2.24–2.86` 秒，转写估计为 `1.68–2.40` 秒。点词时可借助上下文回听。用上面的 Windows 浏览器验收命令可复核高亮、播放中跳转、点词、重启恢复和回放样本一致性。

## 找回历次练习

在录音验收页的「已有文章」选择要查看的文章，点击「查看练习历史」。列表按保存顺序从新到旧展示该文章各版的首读、录音时长和关联的重读次数。超过 20 条可点击「加载更早的首读」。

点击一条首读链接可以打开当时的原文、完整首读和关联的整句重读。可以直接保存该报告的网址。文章后来改版时，旧报告依旧使用录音对应的版本。从报告返回列表时，会重新读取该文章最近的练习和重读次数。

本机接口是 `GET /api/articles/{article_id}/history`。响应的 `attempts` 包含首读摘要，如有下一页，用 `?before=<next_before>` 继续读取。已有文章没有练习时会返回空列表。复跑 Windows 浏览器验收可核对两版文章的历史顺序、链接、重读数及重启后的原音。

## 对比两次首读

1. 在「已有文章」选择文章，再点「查看练习历史」。用「基准首读」和「对照首读」选择两条记录后，点击「对比首读」。更早的记录可先点「加载更早的首读」展开。
2. 并排查看录音时长、识别词数、每分钟识别词数和疑似漏读提示。每分钟识别词数按整段录音时长估算，包含录音里的静音和停顿。可分别播放两次完整录音，有匹配的词时间或相邻片段时可以在同一页回听。
3. 如果文章版本、评测版本或识别模型配置有差异，页面会提示具体原因。较早的首读可能缺少词表等配置记录，仍可从历史打开并分别回听。换模后可用新配置的两次首读进行对比。

对比使用已保存的报告。疑似漏读按原版字符位置配对，所以同一个词在文中出现几次时，提示仍对应各自的位置。词数、词速和疑似漏读基于转写，适合结合原声核对。

本机接口为 `GET /api/articles/{article_id}/history/compare?baseline_id=<基准首读ID>&candidate_id=<对照首读ID>`。返回结果的 `comparable` 表示可比性。可复跑上面的 Windows 浏览器验收，检查同版本的并排指标、两段录音以及跨版本提示。

## R003 本机声学评分

在朗读报告的「发音表现」中点「获取学习参考分」。单句 3～10 词使用 R003.9，其他范围交给 R003.44 评估。短句最长 15 秒。模型拒评时不出分。正式评分开关只影响当前录音，开启后以同一参考值保存本轮正式综合分，关闭后清除正式分。悬停、聚焦或点按 i 查看限制。用户选择不代表模型已通过独立验证。整篇误差未知。开启后在学习记录显示本轮分数，专项训练中按文章版本、范围、模型与评分体系统计。至少三个有效维度才绘制雷达。短句仅有综合分。参见[研究源码与部署](../experiments/acoustic-research/README.md)。

运行依赖本机 local/cache/E032/venv/Scripts/python.exe、local/acoustic-research/R003/runtime9/coach.py、passage44.py 和相应冻结资源。命令行使用这套解释器分别运行 coach.py --verify 和 passage44.py verify 检查环境。模型、录音和回执无需上传。应用在 reading.wav 旁存 r003.json，按录音、原文版本、范围和评分口径复用。整篇研究程序还会在 R003/passage34 下保存独立的本机研究回执，清除应用记录不会清理研究目录。

基线 12a8a6ef9c6cdb1e8f33875b4b94f904f44aa9e9。Windows 本机 GPU 环境，node --test tests/test*.mjs 通过 30 项，SpeakAI Python -B -m unittest discover -s tests 分别加 -p test_*api.py 和 -p test_r003.py 通过 27 和 2 项。隔离数据库用测试转写器和真实评分器上传 SpeechOcean762 000030012（88.91，直接调用约 43 秒）及 natural/210.wav（88.01，69/69 词，约 28 秒）。POST /api/attempts/{id}/r003?official=false、true，GET 复读，再 POST false，确认参考分保持、正式分随开关保存和清除。待复核本人录音、安卓真机新开关及同学电脑部署。
