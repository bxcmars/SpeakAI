# 文章库后端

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
