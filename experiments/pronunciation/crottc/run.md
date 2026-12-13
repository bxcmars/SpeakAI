# E032 复现步骤

在已按 [PR #26 复现说明](../pronunciada-reading-review.md)准备好的 Windows 11 项目根目录操作。按项目约定确认下载位置。本轮在 D 盘 SpeakAI 项目的 `local` 内分别使用 `models\crottc-if`、`cache\E032`、`data\pronunciation\public\E032`。运行前核对[来源与授权记录](sources.json)和[预案](protocol.md)。远程下载和离线推理分开执行。

## 1．核对项目与数据前置条件

```powershell
Set-Location D:\Homework\SpeakAI
conda activate SpeakAI
git status -sb
git rev-parse HEAD
git merge-base HEAD 6d5f1761ff49fff5ef3175608547290332a52433
python -V
python -B -m pip check
$env:PYTHONUTF8 = '1'
$e = (New-Item -ItemType Directory -Force local/cache/E032).FullName
$env:TEMP = $e
$env:TMP = $e
$env:PIP_CACHE_DIR = "$e/pip"
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
$env:HF_HOME = "$e/hf"
$env:TORCH_HOME = "$e/torch"
$env:MPLCONFIGDIR = "$e/mpl"
$env:NUMBA_CACHE_DIR = "$e/numba"
$env:PYTHONNOUSERSITE = '1'
$py = "$e/venv/Scripts/python.exe"
```

合并基点应为 PR #26 的 `6d5f1761ff49fff5ef3175608547290332a52433`。本轮主环境 Python 3.12.16，原项目依赖检查通过。公开对照依赖此前的 L2-ARCTIC pilot、holdout、逐音素 predictions.jsonl、holdout-v1.json、MFA v3.0.0 美式 ARPA 词典和 Pronunciada 模型缓存。缺失时按[公开验证](../pronunciada-public-validation.md)和[独立说话者流程](../pronunciada-reading-review.md)准备。个人回放还需要 product-six-microphones.json、对应的原始 WAV 及 E031-audit/P05.json，均不随仓库分发。

## 2．只为研究创建独立环境

```powershell
if (!(Test-Path -LiteralPath $py)) {
    python -B -m venv "$e/venv"
    if ($LASTEXITCODE) { throw '创建环境失败' }
    & $py -B -m pip install --require-hashes --only-binary=:all: -r experiments/pronunciation/crottc/windows-py312.txt
    if ($LASTEXITCODE) { throw '请检查对应版本与平台的 wheel 和摘要' }
}
& $py -B -m pip check
& $py -B -c "import sys, torch; print(sys.executable, torch.__version__, torch.cuda.is_available())"
python -B -m experiments.pronunciation.crottc.bundle --download
if ($LASTEXITCODE) { throw '未通过模型检查' }
python -B -m experiments.pronunciation.crottc.bundle
```

目标为 64 位 Windows、CPython 3.12、torch 和 torchaudio 2.7.1+cu118。独立环境不继承主环境软件包。锁定 72 个本机 wheel，含 SpeechBrain 1.0.3、Transformers 4.57.0、HyperPyYAML 1.2.2、setuptools 80.9.0。作者 requirements.txt 的 huggingface_hub 0.33.2 与 Transformers 要求的 ≥0.34 且 <1.0 冲突，本次用 0.35.3。运行代码导入 wandb，补装 0.22.2 并禁用上报。训练或其它路径的 ctc_segmentation、flashlight-text、accelerate、peft 没有加入本机推理环境。[PyPI 已撤回 4.57.0](https://pypi.org/project/transformers/4.57.0/)，复现依赖精确版本和摘要。

首次运行校验固定修订下的 27 个文件，包括包装器、YAML、词表、运行代码与权重。只下载缺失文件，临时文件通过 SHA-256 后才移入缓存。已有文件损坏或多出文件会拒绝运行，不覆盖原文件。离线时去掉 `--download`。权重加载使用 PyTorch 限制反序列化模式。YAML 和 Python 仍会运行上游代码，升级修订时要重新审查。不要在模型路径直接启动会写入字节码的命令。

## 3．从固定修订准备测试数据

```powershell
$db = 'local/data/pronunciation/public/E032/EpaDB'
$rev = 'c697e2994d227e8fd7d48bc014e12777a0292424'
if (!(Test-Path -LiteralPath $db)) {
    git clone --depth=1 --filter=blob:none --no-checkout https://github.com/donggangj/EpaDB.git $db
    if ($LASTEXITCODE) { throw 'EpaDB 下载失败' }
    git -C $db config core.autocrlf false
    git -C $db sparse-checkout set --no-cone '/readme.md' '/test/reference_transcriptions.txt' '/test/spkr*/annotations_1/*_[1-6].TextGrid' '/test/spkr*/labels/*_[1-6].csv' '/test/spkr*/transcriptions/*_[1-6].lab' '/test/spkr*/waveforms/*_[1-6].wav'
    if ((git -C $db rev-parse HEAD) -ne $rev) { git -C $db fetch --depth=1 origin $rev }
    git -C $db checkout --detach $rev
}
git -C $db rev-parse HEAD
git -C $db status -sb
```

期望 20 人 98 条完整样本。复用现有目录时核对 HEAD 和未提交修改，准备脚本会拒绝错误的修订及已修改的测试文件。数据来源、引用及变换见[来源记录](sources.json)。

## 4．准备输入和运行

以下命令用于有六条录音的开发机。公开数据复现时从第一条 inputs 命令去掉 `--private`，只执行 gpu-full、cpu-public 和 `python -B -m experiments.pronunciation.crottc.compare --run gpu-full --cpu-public cpu-public`。所有常用入口均跳过未分窗的 P05。

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:PYTHONPATH = (Resolve-Path local/models/pronunciada/site).Path
python -B -m experiments.pronunciation.crottc.inputs --private --baseline
if ($LASTEXITCODE) { throw '请检查已有回执或输入清单' }
Remove-Item Env:PYTHONPATH
& $py -B -m experiments.pronunciation.crottc.worker cuda:0 gpu-full --set all
if ($LASTEXITCODE) { throw '请核对 GPU 推理日志' }
& $py -B -m experiments.pronunciation.crottc.worker cpu cpu-bench --set bench
if ($LASTEXITCODE) { throw '请核对 CPU 推理日志' }
& $py -B -m experiments.pronunciation.crottc.worker cpu cpu-public --set public
& $py -B -m experiments.pronunciation.crottc.probe
& $py -B -m experiments.pronunciation.crottc.worker cpu cpu-frames --set all --frames-only
python -B -m experiments.pronunciation.crottc.compare --run gpu-full --cpu cpu-bench --cpu-public cpu-public --cpu-frames cpu-frames
```

- 主环境准备 206 个公开输入并用 Pronunciada 1.3.0 FP16、strictness 0.5、CPU 两线程重算。添加 private 后共 222 条，含五条短录音和 11 个 P05 窗口。离线 worker 使用四个 CPU 线程、单条处理。CPU 强制 FP32，CUDA 使用作者默认配置，未另做量化或更换模型。
- 只做安装自检可运行 `& $py -B -m experiments.pronunciation.crottc.worker cpu smoke --set quick`。运行时按行刷新 JSONL。CPU bench 为 16 条，GPU all 为 222 条。兼容 E032 原清单中的第 223 条整篇记录，始终跳过它。单条异常记录失败类型，输入变化或错误缓存直接停止。主试验与仅帧速度探针不能互相替代。
- 本次 P05 整段 CUDA 联合解码已手动停止，记为性能失败。不要重跑。复核原始数据时，只在上述 compare 命令末尾追加 `--stopped-whole`，读取 `local/evidence/E032-P05-stop.json` 并核对 GPU 回执 SHA-256。其他批次不沿用这次的停止记录。CPU 窗口取自 cpu-bench，未采集帧时刻。原 cpu-frames 有一条额外整段帧探针，不能代替联合解码。设备测试部分时段有其他本机任务，耗时用于评估可用性。
- 结果在 `local/reports/pronunciada/E032`。模型原始回执以新建方式写入，重跑 worker 请换输出名。已有完整回执时只运行 compare。重新准备另一组输入前，先将整轮本地回执另行归档，避免混用不同样本。compare 检查样本、设备、解码一致性、模型修订、策略和历史结果。只在本机输出 `gpu-full-summary.json` 和两种解码的逐条审计日志。
- 原始回执与重跑时间可能因设备调度、文件缓存不同而变化。模型加载、输入时长、峰值和解码分别报告。不同设备可能输出不同序列，不能要求 CPU 与 CUDA 逐音素相同。

## 5．E033 离线帧级回归

复用 E032 输入、baseline 与 gpu-full。主候选为单次声学前向的逐帧最大值，先合并连续同标签，再去控制符和静音。敏感性检查只增加固定的 2∶1 留在原音素的先验，保留空白与静音隔断。两条路径都不读参考文本。禁止按重复字符串删音。沿用原分母、分组和 80% / 65% / 70% 三个候选条件。原标签折叠、词表外音仍计入。共同漏检另做排序核查，每句至多一个候选，不计入主结果。所有样本都是复测。若两个相邻的同音目标共享一段声学证据，单列为歧义。平滑序列只评估识别，不赋予新的音素边界。

```powershell
& $py -B -m experiments.pronunciation.crottc.worker cuda:0 gpu-direct --capture --set all
& $py -B -m experiments.pronunciation.crottc.worker cpu cpu-direct --capture --set all
python -B -m experiments.pronunciation.crottc.frame_eval > local/reports/pronunciada/E033/metrics.json
```

可选同机计时用 `& $py -B -m experiments.pronunciation.crottc.worker cuda:0 e033-bench --set bench` 重跑联合解码。给 frame_eval 增加 `--bench e033-bench`，检查短句及窗口与历史序列一致后再比较耗时。复现超时用 `& $py -B -m experiments.pronunciation.crottc.worker cpu timeout-check --capture --set quick --timeout 0.001`，应记录 Timeout 并返回非零。使用没有真人录音的公开清单时跳过 bench。

仅处理 15 秒以内的短音频与 E031 已通过的 P05 窗口。每次加载上限 150 秒，每条默认 30 秒。超时终止子进程，记录失败，下一条重新加载。失败批次保留已完成行并以非零状态退出。帧回执含敏感声学数据，仅保存在本机 E033 目录。

## 6．回归检查

```powershell
python -B -m unittest discover -s tests -p 'test_*.py'
node --test --test-isolation=none tests/test_frontend.mjs tests/test_acoustic.mjs tests/test_browser_recording.mjs
python -B -m pip check
& $py -B -m pip check
git status -sb
git diff --check
git check-ignore -v -- local/audio/attempt.wav local/models/model.onnx
git rev-parse HEAD
```

页面复测沿用 [E031 常规入口的 Edge 命令](../pronunciada-reading-review.md)，省去 P05 路径读取并保持 `$env:SPEAKAI_ACCEPTANCE_LONG_WAV = $null`。前端、服务路由、数据库和产品配置保持原样。
