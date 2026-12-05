# 文章库后端实施计划

> 执行按测试驱动开发推进，可用 `superpowers:executing-plans` 或 `superpowers:subagent-driven-development` 逐项核对。

**目标** 让用户在 Windows 本机导入粘贴文本或 TXT，校对后保存，重启应用仍能打开当前版本和旧版本。

**架构** FastAPI 提供本机 HTTP 接口。SQLite 保存文章、不可变版本和段句位置。TXT 提取返回待校对文本，确认保存后才创建版本。

**技术** Windows `SpeakAI` 的 Python 3.12，FastAPI 0.165.1，Uvicorn 0.55.0，Pydantic 2.14.4，python-multipart 0.0.34 和 Python 标准库 SQLite。

**依据** [SpeakAI 设计与实施路线](../specs/2026-12-02-speakai-design.md)第 7 节和第 10 节。

## 通用约束

- 从当前确认的 `main` 基线开短分支。实验分支的现有改动留在原工作区。
- 服务默认监听 `127.0.0.1`。数据库默认位于 `local/db/speakai.sqlite3`，支持 `SPEAKAI_DB_PATH` 指定测试路径。
- 以 README 的两句短文作为首条验收数据。保留原标点与正文顺序，段句和词位置以同一版本正文中的字符偏移为准。
- 本阶段交付文章库接口和 Windows 启动入口。网页视觉由用户提供模板后确定。

## 任务 1 · 文章版本与段句存储

文件包括 `server/storage.py`、`server/text.py` 和 `tests/test_article_library.py`。

- [x] 先加数据库测试。创建文章并提交编辑版后，关闭并重开数据库。验证旧版本仍返回原始两句和同样的段句位置，新版本使用新的版本 ID，列表显示最新标题。
- [x] 测试指定另一文章的版本 ID 会返回未找到，空正文会被拒绝。同一文章的两个并行写入需要生成不同的版本号并保留两个版本。
- [x] 运行 `python -B -m unittest discover -s tests -p test_article_library.py`，确认测试在存储实现缺失时失败。
- [x] 实现 `ArticleStore(path: Path)`。提供 `create(title, body)`、`add_version(article_id, title, body)`、`get(article_id, version_id=None)` 和 `list_articles()`。在一次写事务内追加版本与段句记录，数据库约束保证版本号唯一。
- [x] 对 CRLF 和 LF 文本使用统一行尾。测试带引号的句末、常见缩写以及小数。用位置断言校对展示文本。运行同一命令，期望全部通过。

## 任务 2 · TXT 导入、HTTP 接口及 Windows 复测

文件包括 `server/main.py`、`server/requirements.txt`、`scripts/start-local.ps1`，复用任务 1 的测试文件。

| 接口 | 返回结果 |
| --- | --- |
| `GET /api/health` | 200 和服务就绪状态 |
| `POST /api/imports` | multipart 的 `file` 字段接收 UTF-8 TXT，返回文件名与待校对正文，兼容 UTF-8 BOM |
| `POST /api/articles` | 用 JSON 的 `title` 与 `body` 建一篇文章，返回文章 ID、版本 ID 及段句位置 |
| `POST /api/articles/{id}/versions` | 用同一请求体保存新版本，返回新的版本 ID |
| `GET /api/articles` | 按最近编辑顺序返回文章与当前版本 |
| `GET /api/articles/{id}` | 默认当前版本。传 `version_id` 后返回指定旧版本 |

- [x] 先加 HTTP 测试。TXT 导入保留括号与标点，带 BOM 时正文开头无 BOM。空正文、无效编码和非 TXT 文件均返回可区分的错误。不存在的 ID 返回 404。
- [x] 通过子进程用正常 Uvicorn 入口启动服务。用 200 响应判定就绪，保存两句样例，编辑后关闭并重启服务，分别请求新旧版本并比较全文、版本号和段句位置。
- [x] 运行测试并确认新用例在 HTTP 实现缺失时失败。
- [x] 实现 `create_app(database_path: Path) -> FastAPI` 和模块入口 `server.main:app`。将已验证的应用依赖版本写入依赖说明。启动脚本从项目根目录执行 `python -m uvicorn server.main:app --host 127.0.0.1 --port 8765`。
- [x] 运行新旧测试、`python -B -m pip check`、`git status -sb`、`git diff --check`、`git check-ignore` 和 `git rev-parse HEAD`。将保存、编辑、重启三个环节的实际请求与响应写入进展记录。
