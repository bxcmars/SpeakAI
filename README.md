# SpeakAI

**本地优先的 AI 英语文章朗读与发音智能评测平台**

SpeakAI 面向英语学习者。用户导入自己的英语文章，听取本地 AI 示范读音，通过跟读或独立朗读进行练习，再查看识别、对齐和发音分析结果，并针对问题片段重练。核心语音处理尽可能在 Windows 本机完成，日常使用不依赖第三方 API Key。

## 项目文档

- [项目目标与验收要求](docs/PROJECT_GOALS.md)
- [数据集使用与真人录音验证方案](docs/DATASET_AND_VALIDATION_PLAN.md)
- [Codex 项目约定](AGENTS.md)

## 数据与验证策略

优先使用公开数据集，减少不必要的自录工作：

| 数据集 | 主要用途 |
|---|---|
| [SpeechOcean762](https://www.openslr.org/101/) | 发音评分与专家标注对照 |
| [L2-ARCTIC](https://psi.engr.tamu.edu/l2-arctic-corpus/) | 人工标注子集的音素错误分析；遵守 CC BY-NC 4.0 |
| [Mozilla Common Voice](https://common-voice.github.io/common-voice-docs/en/datasets/) | ASR 识别和说话者/口音泛化测试；核对下载版本许可 |
| [LibriSpeech](https://www.openslr.org/12/) | 按需补充 ASR 基准 |

公开数据没有覆盖的场景，再补充少量经同意的真人录音。项目最终必须使用少量真人录音验收真实麦克风、ASR、文章对齐、报告、问题回听、重练和历史记录。TTS 合成音用于播放、缓存、时间轴和界面链路测试，不用于证明真人发音评分准确性。程序构造的文本错误案例只验证对齐逻辑，不代替声学评测。

所有数据集须记录版本、来源、许可和引用；原始语料、模型、缓存和真人录音不提交 Git。具体使用规则见数据集方案。

## 第一条验收样例

> I usually read aloud after class. It helps me notice the words I miss.

1. 导入短文并核对文本。
2. 播放第一句示范读音。
3. 首读时故意漏掉第一句的 **aloud**，第二句正常读完。
4. 检查系统是否提示疑似漏读，并能回听对应录音上下文。
5. 重读第一句，比较两轮识别和评测结果。

这是项目验收目标；未完成的功能不得描述为已实现。

## 开发环境与协作

- Windows 11；目标硬件 NVIDIA RTX 4060。
- 两名成员共用一台电脑，轮流操作并交叉复核。
- Python 后端原则上共用一个项目级 Conda 环境；前端 Node.js 工具链独立。
- 使用 Git 分支和 Pull Request 管理阶段成果；提交前检查 git status -sb 和 git diff --check。
- 每周记录实际完成内容、实验输入、模型版本、命令、结果、问题和真实 AI 辅助开发截图。

## 本地数据

公开语料、真人录音、模型权重、文章和缓存放在本地数据目录并通过 .gitignore 排除。仓库只保留数据说明、准备脚本、字段 schema、评测代码和不含个人信息的汇总结果。

## 当前状态

本仓库文档定义项目目标和验证规范。模型、评分能力和产品功能均按阶段开发与实测；README 中的目标流程不代表所有功能已经完成。
