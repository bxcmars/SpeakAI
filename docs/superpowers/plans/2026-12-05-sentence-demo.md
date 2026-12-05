# 按句生成示范音实施计划

> 按测试驱动开发流程执行。完成一步后记录实际结果。

**目标**　从已保存的文章版本选中一句，通过本机服务生成并播放 WAV。

**依据**　[项目设计中的示范语音](../specs/2026-12-02-speakai-design.md#8-语音处理与重练实现)和 README 的两句短文。

**环境**　Windows、`SpeakAI` Conda、FastAPI、SQLite、已有 Kokoro ONNX 权重、CPU。首版使用美式 `af_heart`、正常语速。网页视觉等用户提供模板后确定。

## 1. 锁定文章版本和本机音频缓存

- [x] 在 `tests/test_article_api.py` 中通过真实 HTTP 验证指定版本的句子，错版本、其他文章和单词 ID 返回 `404`，有效句在模型缺失时返回 `503`，文章服务仍可使用。
- [x] 在 `tests/test_sentence_demo.py` 验证相同文本复用缓存，文本及模型文件变化会生成另一份缓存，失败时可重新请求。
- [x] 在 `server/main.py` 接入 `GET /api/articles/{article_id}/versions/{version_id}/sentences/{sentence_id}/demo`。使用已有文章存储返回指定版本内的句子。
- [x] 在 `server/demo.py` 接入现有 Kokoro ONNX 的 CPU 模式，首次请求时加载模型。将文本、预处理、语音设置、模型文件哈希及引擎版本纳入缓存键，原子写入本机 WAV，响应允许浏览器分段读取。

## 2. 运行 Windows 本机验收

- [x] 用 `scripts/start-local.ps1` 实际启动应用，导入两句短文并取出首句的 ID。请求首句，验证返回 `audio/wav`，其 PCM 能解码，重复请求复用同一个文件。
- [x] 将 `class` 改为 `school` 保存第 2 版。同一服务重启后验证两版首句仍各自对应原 WAV。记录实际耗时、提交号和待核听项。
- [x] 在 `server/README.md` 补上可复现的播放步骤。在进展记录中留下验收输出，复跑文章库、TTS、ASR 及仓库检查。
