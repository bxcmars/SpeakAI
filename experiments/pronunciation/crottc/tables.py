"""Produce editable, aggregate Markdown tables. No audio, transcriptions or private IDs."""

LABEL = {"epa": "EpaDB", "upstream6": "上游测试 6 人", "overlap12": "重叠风险 12 人", "mixed18": "混合 18 人"}
SYSTEMS = [("main", "predicted", "主序列"), ("ctc", "predicted", "CTC 探索")]
BASE = ("main", "baseline", "Pronunciada")


def pct(v):
    return "—" if v is None else f"{100*v:.2f}%"


def dec(v):
    return "—" if v is None else f"{v:.2f}"


def prf(v):
    return [pct(v[k]) for k in ("precision", "recall", "f1")]


def counts(v):
    return " / ".join(str(v[k]) for k in ("tp", "fp", "fn", "tn"))


def interval(v):
    if not v["ci"]:
        return "—"
    return " 至 ".join(f"{100*k:.2f}" for k in v["ci"])


def render(data):
    lines = ["# E032 同一批录音的音素对照", "",
             "表格由 compare.py 生成。主序列采用作者接口的 sequence_text。CTC 探索取同一模型返回的帧路径，"
             "不参与预设判定。混合组包含上游测试组和重叠风险组，不能重复相加。破折号表示没有分母或无法提供。"
             "详见[复现与限制](README.md)和[测试预案](protocol.md)。"]

    def row(*items):
        lines.append("| " + " | ".join(map(str, items)) + " |")

    def table(title, note, fields):
        lines.extend(["", "## " + title, "", note, ""])
        row(*fields)
        row(*(["---"] + ["---:"] * (len(fields) - 1)))

    table("预设目标", "两个样本组分别检查，三个目标都达到才能进入下一轮审查。许可和人工复核须另外通过。",
          ["适用范围", "精确率", "召回率", "F1"])
    row("候选要求", *("≥" + pct(v) for v in data["goals"].values()))
    for group, checks in data["checks"].items():
        row(LABEL[group] + "主序列", *("达到" if v else "未达到" for v in checks.values()))

    table("错误检测", "仅比较同一批有基线配对且候选成功返回的位置。替换和删除均算错。全目标召回对每个系统"
          "使用自身全部可检位置，以该组全部人工目标错误为分母，无法判断的错误计作漏检。插入另报。",
          ["样本", "系统", "配对", "TP / FP / FN / TN", "精确率", "召回率", "F1", "全目标召回"])
    for group, label in LABEL.items():
        for path, field, system in [BASE, *SYSTEMS]:
            stats = data[path][group][field]
            row(label, system, stats["n"], counts(stats), *prf(stats), pct(stats["all_recall"]))

    table("覆盖和弃权", "主序列出现多个同代价位置时仍按预案计分，不能用于定位。稳定位置包括唯一删除。"
          "同音异标指归一化后目标与实际相同、人工仍标替换的目标，保留原错误标签。",
          ["样本", "录音", "目标", "人标错误", "同音异标", "基线未配对", "主序列整条弃权", "配对率", "主序列稳定", "可唯一回听候选"])
    for group, label in LABEL.items():
        s = data["main"][group]
        row(label, s["n"], s["targets"], s["errors"], s["collapsed"], s["targets"]-s["matched"],
            f'{s["failed"]}/{s["n"]}', pct(s["paired"]/s["targets"]), s["aligned"], s["listen"]["tp"]+s["listen"]["fp"])

    table("实际音素识别", "PER 分母为人工听辨序列长度，含增音，不含删除。未知音仍占位置。编辑数来自听辨序列与输出，"
          "和原文目标上的错音类型是两种比较。ABAB 是去除静音后至少一次连续重复相邻双音的录音数，"
          "包括可能的自然重复。Pronunciada 没有独立听辨序列。",
          ["样本", "解码", "弃权", "人标音素", "音表外人标", "输出音素", "未知输出", "ABAB", "替换 / 删除 / 插入", "PER"])
    for group, label in LABEL.items():
        for path, _, system in SYSTEMS:
            s = data[path][group]
            row(label, system, s["failed"], s["heard"], s["unknown"], s["output"], s["unknown_output"], s["repetitions"],
                " / ".join(str(s["edits"][k]) for k in ("s", "d", "a")), pct(s["per"]))

    table("错误类型和诊断", "前两列命中只要求检出错误。分型列按命中类型数 / 该类预测数。替换音还要求识别与"
          "人工听辨相同。插入按完整录音的目标间隙统计，同一间隙内按音素多重集取交集。",
          ["样本", "解码", "替换 / 删除真值", "基线检出", "候选检出", "替换分型", "替换音也对", "删除分型", "插入真值 / 预测 / 同间隙 / 同音"])
    for group, label in LABEL.items():
        for path, _, system in SYSTEMS:
            s = data[path][group]
            pair = lambda key: f'{s["s"][key]} / {s["d"][key]}'
            typed = lambda tag: f'{s[tag]["typed"]}/{s[tag]["flagged"]}'
            row(label, system, pair("n"), pair("baseline"), pair("predicted"), typed("s"), s["s"]["named"],
                typed("d"), " / ".join(str(s["additions"][k]) for k in ("actual", "predicted", "at_gap", "exact")))

    table("时间定位", "人工有合法时段且实际发出音素的目标才算可测。仅唯一匹配的 CTC 峰可用于候选定位。"
          "误差为毫秒绝对误差均值。共同子集只比较双方都有时间的位置，可能偏向清晰发音。",
          ["样本", "系统", "测得 / 可测", "起点", "终点", "无交集", "共同数", "共同起点", "共同终点"])
    for group, label in LABEL.items():
        for path, field, system in [BASE, *SYSTEMS]:
            s = data[path][group]
            a = s["baseline_time" if field == "baseline" else "frame_time"]
            both = s["common_native" if field == "baseline" else "common_frame"]
            row(label, system, f'{a["n"]}/{a["eligible"]}', dec(a["start_ms"]), dec(a["end_ms"]), a["disjoint"],
                both["n"], dec(both["start_ms"]), dec(both["end_ms"]))
    lines.extend(["", "Pronunciada 的共同数以主序列为对照。CTC 探索的共同位置对应下表的基线误差。", ""])
    row("样本", "CTC 共同位置的基线起点", "基线终点")
    row("---", "---:", "---:")
    for group, label in LABEL.items():
        common = data["ctc"][group]["common_native"]
        row(label, dec(common["start_ms"]), dec(common["end_ms"]))

    table("文本目标和双模型一致性", "仅文本目标取既有 MFA 词典第一读音，唯一映回人标且在主配对内才比较。"
          "双方均报错、可核听两项的召回分母保持完整配对错误数。可核听还要求单一词典读音、两种对齐稳定一致且双方时段重叠，"
          "仍未通过教学验证。",
          ["样本", "检查", "分母", "TP / FP / FN / TN", "精确率", "召回率", "F1", "模型冲突数"])
    for group, label in LABEL.items():
        s = data["main"][group]
        for key, check in (("projected", "仅文本目标"), ("joint", "双方均报错"), ("listen", "可核听")):
            v = s[key]
            row(label, check, v["n"], counts(v), *prf(v), s["conflicts"] if key == "joint" else "—")

    table("说话者重采样", "以说话者为单位，有放回抽取 10,000 次，种子 20261213。列出 95% 百分位区间，"
          "系统值单位为 %，主序列减基线的配对差单位为百分点。只有六人时区间不稳定。",
          ["样本", "系统", "精确率", "召回率", "F1", "最少有效次数"])
    for group, label in LABEL.items():
        for field, system in [("baseline", "Pronunciada"), ("predicted", "主序列"), ("difference", "配对差")]:
            sets = [data["main"][group]["bootstrap"][metric][field] for metric in ("precision", "recall", "f1")]
            row(label, system, *(interval(v) for v in sets), min(v["n"] for v in sets))

    for level, title in (("language", "按母语"), ("speaker", "按说话者")):
        table(title, "仅公开语料代号。每行按同一组目标统计。上游测试组每种母语仅一人，不据此推断口音差异。",
              ["样本", "母语", "人数" if level == "language" else "公开代号", "配对 / 目标", "基线 TP / FP / FN / TN",
               "基线 P / R / F1", "主序列 TP / FP / FN / TN", "主序列 P / R / F1", "PER"])
        for group, label in list(LABEL.items())[:3]:
            for key, v in data["main"][group][level].items():
                language = key if level == "language" else v["language_name"]
                row(label, language, v["speakers"] if level == "language" else key, f'{v["paired"]}/{v["targets"]}',
                    counts(v["baseline"]), " / ".join(prf(v["baseline"])), counts(v["predicted"]),
                    " / ".join(prf(v["predicted"])), pct(v["per"]))

    if "devices" in data:
        table("跨设备复核", "另用 CPU 跑同一套完整接口。比较包含静音的原始序列，并单独统计两台处理器在同一目标上"
              "给出不同错误标签的次数。CPU 结果只作复核，验收仍以预定主试验为准。",
              ["样本", "原始序列相同", "错误标签不同", "CPU 弃权", "CPU 精确率", "CPU 召回率", "CPU F1", "CPU PER"])
        for group, label in LABEL.items():
            v = data["devices"][group]
            row(label, f'{v["identical"]}/{v["n"]}', f'{v["changed"]}/{v["comparable"]}',
                v["failed"], *prf(v["predicted"]), pct(v["per"]))

    if "performance" in data:
        perf = data["performance"]
        systems = {"native": "Pronunciada CPU", "cpu": "CROTTC CPU", "gpu": "CROTTC CUDA",
                   "cpu_frames": "仅帧 CPU", "gpu_frames": "仅帧 CUDA", "cpu_public": "CROTTC CPU 公开组"}
        mib = lambda v: dec(v/1048576) if v else "—"
        table("本机加载", "启动到就绪包括摘要校验、导入与加载。CUDA 仅统计 PyTorch 分配峰值。",
              ["系统", "模型加载秒", "启动到就绪秒", "加载显存 MiB"])
        for key, s in perf["meta"].items():
            row(systems[key], dec(s["load_s"]), dec(s.get("startup_s")), mib(s.get("load_gpu_bytes")))
        table("本机推理", "每条一次，包含读音频和解码。RTF 为总耗时除以输入总时长。内存为进程截至该组结束的工作集峰值，"
              "显存为组内单次推理最高分配量。窗口时长按调用相加。失败行只表示耗时，不能视作有效输出。",
              ["系统", "输入", "失败 / 总数", "音频秒", "累计秒", "中位秒", "RTF", "内存 MiB", "显存 MiB", "非静音输出", "CTC 峰数"])
        for key, name in (("public", "公开"), ("short", "短录音"), ("windows", "P05 窗口"), ("whole", "P05 整段")):
            for system, s in perf["series"][key].items():
                if system == "identical":
                    continue
                row(systems[system], name, f'{s["failed"]}/{s["calls"]}', dec(s["duration"]), dec(s["total"]),
                    dec(s["median"]), dec(s["rtf"]), mib(s["rss"]), mib(s["gpu"]),
                    s["tokens"] if s["tokens"] is not None else "—", s["peaks"] if s["peaks"] is not None else "—")
        if "gpu_frames" in perf["meta"]:
            table("帧分支复查", "逐条比较每个非静音峰的音素、开始和结束，缺失输出不计一致。"
                  "优先对照同设备完整接口，未运行 CPU 公开组时该组对照 CUDA。主序列按包含静音的完整 token 比较。"
                  "仅帧路径省去联合搜索，不能当作完整接口的耗时或新验收结果。",
                  ["输入", "调用", "主序列 CPU 与 CUDA 全同", "仅帧 CUDA 与完整接口峰相同", "仅帧 CPU 与完整接口峰相同"])
            for key, name in (("public", "公开"), ("short", "短录音"), ("windows", "P05 窗口"), ("whole", "P05 整段")):
                values = perf["series"][key]
                row(name, values["gpu"]["calls"], values.get("identical", "—"), values["gpu_frames"]["matching"],
                    values["cpu_frames"]["matching"])
    return "\n".join(lines) + "\n"
