# SpeakAI 声学评分研究与应用

本目录保存从 R001、R002 到 R003.44 的研究源码、冻结清单、历史方案和实验结论。先读[短句指标](R003/上线指标-20261221.md)、[整篇结果](R003/整篇估分-20261221.md)和[应用说明](../../server/README.md)。阶段记录反映当时状态，里面的录音、训练数据、逐条回执和绝对路径链接仅在原研究机可用。历史版本与当前版本共享模块名，请勿把全部目录一起加入 Python 路径。

| 内容 | 入口 |
| --- | --- |
| 基线与自训练 | [R001](R001.md)、[R002](R002.md) |
| 短句训练、校准、导出 | [阶段记录](R003/阶段记录-20261218.md)、[运行说明](R003/运行说明-本机研究版.md)、[冻结推理](R003/runtime9/coach.py) |
| 整篇迁移与验证 | [方案](R003/方案44.md)、[拟合](R003/fit44.py)、[整篇入口](R003/passage44.py)、[回听说明](R003/整篇运行说明.md) |
| 应用边界 | [后端适配器](../../server/r003.py)、[报告开关](../../web/app/r003.mjs)、[历史统计](../../web/app/insights.mjs) |

## 本机复现

1. 在项目根目录使用现有 SpeakAI Python 运行下方第一条命令。脚本按字节复制缺少的研究源文件到 local/acoustic-research，遇到不同版本会停止。可用 SPEAKAI_LOCAL_DIR 指定已有数据根。冻结校验依赖精确的换行字节。
2. 单独准备有使用权的本机资源。短句需要 [34 项声学文件](R003/runtime9/assets/sha256.json) 和 [19 项识别文件](R003/runtime9/reference-asr/inventory.json)，包括本地训练头、WavLM、HuBERT、词典及 sherpa-onnx。整篇还需 external/praat、passage34/transfer44/bridge.json 和协议所列版本。参数摘要见 report44.py。资源由各自许可约束。Git 不分发模型参数、第三方运行库、原始语料、人工标注或私人回执。缺参数时第一条命令会提示所缺路径，单独克隆不能直接推理。
3. 用本地 GPU 环境依次检查两组资源。以下路径适用于默认数据目录。校验失败时先核对版本和文件摘要。日常运行不会自动下载，也无需运行研究目录中的 fetch 脚本。

~~~powershell
python -B scripts/prepare_r003.py
$py = '.\local\cache\E032\venv\Scripts\python.exe'
$lab = '.\local\acoustic-research\R003'
& $py -B "$lab\runtime9\coach.py" --verify
& $py -B "$lab\passage44.py" verify
~~~

实测 Windows、RTX 4060 Laptop、Python 3.12.16、torch 2.7.1+cu118、numpy 1.26.4、scipy 1.17.1、transformers 4.57.0、Parselmouth 0.4.7。其他电脑仍需验证。研究资料覆盖已参与开发的 SpeechOcean762，尚缺部分独立验证和人工审查凭据，整篇没有独立人工误差结论。

应用按录音单独选择是否记分，不改写研究回执。开启后历史统计按文章版本、范围、模型和评分口径分组。关闭后仅保留参考值。短句没有独立维度，不能用文本匹配率填充雷达图。
