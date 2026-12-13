# Pronunciada 真人验收 · 一次录完六条

用自己的麦克风和正常阅读语速，在 SpeakAI 正式网页完成下面六条。软件负责核对保存、识别、时间、首读关联和影子回执。你只需试听录音并确认能够听清目标位置。六条录音是端到端验收，专家发音量表和上线准确度使用独立的证据。

## 一次准备

1. 先打开 [验收实例](http://127.0.0.1:8766/)。本机已启动独立验收实例并预导入两篇文章时，可直接到下一步。若实例未启动，按[本机服务说明](../../../server/README.md)准备 `SpeakAI` 环境与权重，然后用 PowerShell 启动。单独的数据库便于自动找到这六条。

   ```powershell
   conda activate SpeakAI
   $env:SPEAKAI_DB_PATH = Join-Path (Get-Location).Path 'local/db/pronunciada-acceptance.sqlite3'
   $env:SPEAKAI_PRONUNCIADA_SHADOW = '1'
   .\scripts\start-local.ps1 -Port 8766
   ```

2. 在 Edge 打开 [验收实例](http://127.0.0.1:8766/)。首次点「开始录音」时允许麦克风。若权限不明，先查看 Edge 地址栏的站点权限和 Windows「设置 → 系统 → 声音 → 输入」的音量表。
3. 进入「文章库」，查找 `Pronunciada E2E Short` 和 `Pronunciada E2E Article`。若缺少其中一篇，用「导入文章 → 选择文件 → 提取正文」导入对应的[短文](short.txt)或[完整文章](article.txt)，按上述标题保存。保留原文的段落和标点。若正在开启第二轮验收，请改用新的验收数据库路径。

## 录音顺序与原文

每条都点「开始录音」，朗读后点「结束录音」，试听约两秒，确认声音可辨后点「提交评测」。看到报告和原声播放器再开始下一条。「文章库 → 开始练习」或「退出重读」可以回到整篇朗读。记录编号只用于本次验收，无需写进文章或念入录音。

| 编号 | 页面与目标 | 实际读法 | 提交后的核对 |
| --- | --- | --- | --- |
| P01 | 短文，整篇朗读 | 照读[短文](short.txt)中的两句。 | 能试听，识别结果大意正确，报告可播放原声。 |
| P02 | 同一短文，再次整篇朗读 | `We packed fruit for the morning walk. Later we shared a meal beside the river.` | 查看 `fresh` 的疑似漏读。若出现提示，点回听并确认能听到相邻的 `packed fruit`。未提示也请保留实际录音，供自动分析误差。 |
| P03 | P02 的报告，第一句完整句重读 | `We packed fresh fruit for the morning walk.` | 在「重读范围」下拉框的「完整句」组选第一句，点「开始重读」。重读保存后从报告切换首读和重读，同一位置可以对照回放。 |
| P04 | 退出重读，仍在同一短文整篇朗读 | `My sister studies astronomy at night. She often uses a telescope to look for Saturn.` | 报告仍能回听。Codex 检查影子回执是否识别原文错配并拒绝有效分。 |
| P05 | 完整文章，整篇朗读 | 自然读完[完整文章](article.txt)的三个段落。段间停顿按自己的阅读习惯。 | 回放首段、中段和末段各一处，核对整段录音与文字位置。Codex 检查分句覆盖、时间戳和处理耗时。 |
| P06 | P05 的报告，第二段第三句完整句重读 | `I copied two facts into my notebook and checked their dates.` | 用同一个「完整句」入口重读，验证保存后可以切换 P05 和 P06，原文定位仍在第二段第三句。 |

## 一次交接

在「学习记录」打开 P02 或 P05 一次，确认能找回关联重读。完成后只需告知 Codex 已提交哪些编号，以及有没有听不清、位置没对上或按钮打不开。原声听感和位置以实际观察为准，既有功能误报可以保留供诊断。正常情况下不用提供文件、打分或录制第二轮。若使用了另一数据库，附上该路径即可。

Codex 从本机数据库取六个录音 ID、读取影子回执并核对登记范围。机器能核对 P02/P03 的 `fresh` 转写差异与回放窗、两组父子关联、P04 的有效性结论，以及 P05 的分句处理记录。麦克风音量、实际听到的上下文字和界面操作手感由操作者核对。首轮 P01–P06 已提交，实测结论见[进展记录 E029](../../../docs/progress.md)。录音、数据库、模型原始回执和截图保存在 `local/`。

复核时从仓库根目录执行以下命令。它以只读方式打开验收数据库，只有同标题、同原文版本的一组录音数量和范围吻合时才分配编号，避免把不完整录音误标为通过。若改过数据库位置，加上 `--db <路径>`。刚完成录音且影子任务还未完成时，字段会显示回执暂不可用。

```powershell
python -B -m experiments.pronunciation.pronunciada_acceptance
```
