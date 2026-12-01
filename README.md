# SpeakAI

Local-first English article reading and pronunciation coach.

SpeakAI 是面向英语学习者的本地文章朗读教练。学生导入自己的英文文章，听示范、录下朗读，再根据报告定位到具体词句，听回原录音并重练。核心推理在 Windows 本机完成，日常练习无需第三方 API Key。

## 第一条验收样例

> I usually read aloud after class. It helps me notice the words I miss.

1. 导入短文，核对两句话，播放第一句示范。
2. 首读故意漏掉第一句的 **aloud**，第二句正常读完。
3. 查看报告能否标记疑似漏读。点击 **aloud** 应回听到录音中相邻的 **read after**。
4. 重读第一句，重新打开文章，核对两轮录音都能播放，并比较 **aloud** 的识别结果。

这是朗读主流程的验收目标。当前阶段先验证示范读音。

## 两人如何开始

两人分别用有仓库访问权限的 GitHub 账号，在各自电脑的**空目录**打开 PowerShell，运行：

```powershell
git clone https://github.com/bxcmars/SpeakAI.git .
git status -sb
git remote -v
git rev-parse HEAD
```

默认分支为 `main`。两人核对 `origin` 指向本仓库，并在同一分支比较完整提交号。每阶段从最新 `main` 建一个短分支，提交后发起 Pull Request（PR），由另一人对照验收样例检查并合并。对第一份 PR，克隆后可运行以下命令检出待审版本：

```powershell
git fetch origin
git switch --track origin/setup/repository
git rev-parse HEAD
```

| 建议分工 | 开发任务 | 交叉验收 |
| --- | --- | --- |
| 成员 A | 文章导入、练习界面、录音交互与本地示范合成 | 用 B 提供的录音对照报告，检查问题位置能否回听 |
| 成员 B | 本地转写、文本对齐、发音声学实验与训练数据存储 | 在另一台 Windows 电脑复现 A 的示范实验和练习流程 |

## 实施顺序

| 阶段 | 通过条件 |
| --- | --- |
| 1. 仓库准备 | 两人能获取同一提交，并完成一次分支审阅与合并 |
| 2. 核心模型实验 | 先用同一段英语比较 Kokoro ONNX 和 Piper，留下英美声音样音、命令、耗时和盲听记录。随后分别比较 ASR 词时间和音素声学证据 |
| 3. 环境与文章库 | 按实测选择依赖；队友能启动应用，重启后能打开校正过的文章 |
| 4. 朗读主流程 | 用上面的两句短文跑通示范、录音、疑似漏词回听与重练 |
| 5. 深化评测 | 验收 TXT、DOCX、文本 PDF，复核词级同步、停顿和音素反馈，记录误报实例 |
| 6. 历史与交付 | 对比多次练习；在队友电脑断网完成一次新练习，整理源码、PPT 和 3–5 分钟演示视频 |

## 当前实验

[在 Windows 上运行 Kokoro 与 Piper 示范读音盲听](experiments/tts/README.md)。使用相同的两句短文，生成美式、英式各两份样音，再核对等待时间与听感。

## 本机文件

相对路径均以仓库根目录为起点。运行到对应阶段再创建目录。

| 路径 | 用途 |
| --- | --- |
| `local/models/` | 模型权重、声音包及词典 |
| `local/data/` | 导入原文、语料和人工标注 |
| `local/audio/` | 示范音频、首读和重练录音 |
| `local/db/`、`local/cache/` | SQLite 数据库、推理和播放缓存 |

提交前运行 `git status --short` 检查文件清单。可用 `git check-ignore -v -- local/audio/attempt.wav local/models/model.onnx` 验证两条路径的忽略规则，无需下载模型或创建录音。

第 14–16 周在同一份 Word 周报末尾追加本周进展。每次技术实验记录输入编号、版本、命令、预期与实际结果，保留真实的 AI 交互截图、失败案例和复测证据。最终源码包排除模型与数据。
