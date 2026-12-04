# 本机服务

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

数据库默认位于 `local/db/speakai.sqlite3`。启动前可设置 `SPEAKAI_DB_PATH` 使用另一数据库，例如本地测试文件。打开 PowerShell 后可用 `-Port` 参数选择端口。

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

要查看 TXT 的导入预览，可在 PowerShell 将下面的文件路径换成实际 UTF-8 TXT。校对后使用文章保存接口提交正文。

```powershell
curl.exe --fail -F 'file=@D:/path/to/article.txt' "$api/imports"
```

自动验收会在临时目录创建独立数据库，通过 Uvicorn 实际启动并重启服务。

```powershell
python -B -m unittest discover -s tests -p 'test_article*.py'
```

## 按句播放示范音

本机 `SpeakAI` 环境使用 `requirements.txt` 中的 Kokoro ONNX。确认项目下的 `local/models/tts/kokoro/` 已有 `kokoro-v1.0.onnx` 和 `voices-v1.0.bin`。服务按需在 CPU 加载本机文件，使用美式 `af_heart` 音色和 `1.0×` 语速。首次生成后将 WAV 缓存在 `local/audio/demo/`。如需另用一个本机数据目录，启动前设置 `SPEAKAI_LOCAL_DIR`，模型、示范缓存和默认数据库都相对于该目录。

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

## 重练第一句并对照首读

沿用上节 PowerShell 中的 `$attempt` 和 `$aloud`。在 Windows「录音机」只读 **I usually read aloud after class.**，回听确认 `aloud`、`after class` 都完整后保存。把 `$retryFile` 换成这份录音的实际路径。

```powershell
$retryFile = 'D:/path/to/first-sentence-retry.m4a'
$retryUrl = "$api/attempts/$($attempt.attempt_id)/retries"
$answer = curl.exe --fail-with-body -sS -F "sentence_id=$($aloud.sentence_id)" -F "file=@$retryFile" $retryUrl
if ($LASTEXITCODE -eq 0) { $retry = $answer | ConvertFrom-Json } else { $answer }
```

重练成功时会返回新的 `attempt_id`，`first_attempt_id` 指向之前的首读。`sentence_text` 显示本次练习的原版句子。查看 `aloud` 对照，并分别播放首读和重练。

```powershell
$retry.comparison | Format-List
Start-Process "http://127.0.0.1:8765$($retry.first_audio_url)"
Start-Process "http://127.0.0.1:8765$($retry.audio_url)"
```

`matched` 表示重练转写和原词匹配，`suspected_omission` 表示仍疑似漏读，`unconfirmed` 表示转写差异使该词无法确认。首读范围是整篇，重练只评所选句子。重启服务后执行 `Invoke-RestMethod $retryUrl` 可重新找到每条重练的记录和回放地址。提交新录音时仍用同一个首读地址。
