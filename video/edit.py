"""Cut a one-take screen recording of a run into the finished video.

    .venv/bin/python video/edit.py plan RAW.mp4 [RUN] [--zero S] -o cut.json    # what to speed up, with captions
    .venv/bin/python video/edit.py render cut.json -o final.mp4 [--only 3,4]    # titles, captions, speed, 1080p

The run's own event log says when the model was writing, when a verdict came and when Vivado finished, so the plan is
made from it: verdicts and explanations play at normal speed, waiting is compressed, and nothing is cut out between
the start and the end of the run. The plan is plain JSON, meant to be corrected by hand before rendering.

RAW.json next to RAW.mp4 (written by capture.py) gives RUN and --zero, the second at which the run starts. For a
screen recording, read the clock in the window's title bar at some frame: zero = run_start's time - clock + frame time.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import html
import json
import math
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from rtlflow import events, replay
from rtlflow import state as state_mod
from rtlflow.__main__ import _run_dir
from rtlflow.tui import data, story

W, H, FPS = 1920, 1080, 30
BOX = (1640, 928, 24)  # largest window size and its distance from the top
TITLE_S, END_S = 8, 9  # seconds
CHAPTERS = ["規格", "生成", "驗證", "分析", "修正", "實作"]


def ffprobe(video: Path) -> dict[str, float]:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height:format=duration", "-of", "json", str(video)],
                         capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    return {"w": j["streams"][0]["width"], "h": j["streams"][0]["height"], "d": float(j["format"]["duration"])}


# ---------------------------------------------------------------- plan

def hardware() -> tuple[str, str]:
    """(GPU, what to call this computer)."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    if "," not in out:
        return "", "電腦"
    name, mib = out.splitlines()[0].split(",")
    name = name.replace("NVIDIA GeForce ", "").replace(" GPU", "")
    return f"{name} {float(mib) / 1024:.0f} GB", "筆電" if "Laptop" in name else "電腦"


def clock(evs: list[dict[str, Any]], is_replay: bool, zero: float, speed: float) -> Any:
    """Event time -> second in the recording."""
    if not is_replay:
        start = next(e["ts"] for e in evs if e["type"] == "run_start")
        return lambda ts: zero + ts - start
    busy, open_ = [], {}
    for e in evs:
        kind, _, edge = e["type"].rpartition("_")
        if kind in ("llm", "vivado") and edge == "start":
            open_[kind, e["id"]] = e["ts"]
        elif kind in ("llm", "vivado") and (kind, e["id"]) in open_:
            busy.append((open_.pop((kind, e["id"])), e["ts"]))
    tm = replay.TimeMap(busy, [e["ts"] for e in evs])
    return lambda ts: zero + tm.play(ts) / speed


def compressed(d: float) -> float:
    """Playing time for d seconds of waiting."""
    return d if d <= 3 else min(d, 2.5 + 1.9 * math.log2(1 + d / 15))


def make_plan(raw: Path, run: str | None, zero: float | None, tail: float) -> dict[str, Any]:
    side = replay.read_json(raw.with_suffix(".json"))
    run_dir = _run_dir(run or side["run"])
    zero = side["zero"] if zero is None else zero
    info = ffprobe(raw)
    evs = sorted(events.read(run_dir / "events.jsonl"), key=lambda e: e["ts"])
    st = state_mod.load(run_dir)
    assert st
    at = clock(evs, replay.is_replay(run_dir.name), zero, side.get("speed", 1))
    args = replay.read_json(run_dir / "run.json")
    gguf = Path((args.get("llama_server") or {}).get("model_path") or "").name
    model = data.model_name(gguf) or "本機模型"
    quant = re.search(r"\bI?Q\d", gguf)
    gpu, computer = hardware()
    facts = [f"{model}（{quant[0]} 量化）" if quant else model, "llama.cpp", *([gpu] if gpu else [])]

    marks: list[tuple[float, float, float, int, str, str]] = []   # start, end, rate, chapter, caption, note
    waits: list[tuple[float, float, int, str, str]] = []          # what is going on between them
    load = 0 if replay.is_replay(run_dir.name) else max(0.0, evs[0]["ts"] - st["started"])  # llama-server starting
    marks.append((0, max(0.2, zero - load), 1, 0, f"全部在這台{computer}上執行，不依賴雲端", "模型 " + " · ".join(facts)))
    if load > 3:
        waits.append((zero - load, zero, 0, "載入模型", ""))
    failed, role, judged, blocked = 0, None, False, False  # judged: the newest candidate has its verdict
    for e in evs:
        x, kind = at(e["ts"]), e["type"]
        t = st["tasks"].get(e.get("id") or "", {})
        if kind == "task_start":
            failed, role, judged, blocked = 0, None, False, False
            marks.append((x, x + 6.5, 0.85, 1, "輸入：一份自然語言規格", "生成時只給模型題目，不給測試平台"))
        elif kind == "llm_start":
            if e["role"] == "generator" and role not in (None, "generator") and judged and failed:
                steps = [s for s in story.steps(st, current) if s.is_sim]
                if story.reflection(steps[failed - 1])[1]:
                    marks += [(x + 0.8, x + 8, 0.8, 4, "模型找出失敗的原因", ""),
                              (x + 8, x + 16.5, 0.8, 4, "並寫出修改方法", "")]
            role = e["role"]
        elif kind == "llm_end":
            dec = (e.get("completion_tokens") or 0) / (e.get("decode_tps") or 60) / side.get("speed", 1)
            begin = x - e["seconds"] / side.get("speed", 1)
            tok = f"{e.get('completion_tokens') or 0:,} tokens · {e['seconds']:.0f} 秒"
            if e["role"] == "generator":
                ch = 5 if failed or blocked else 2
                say = ("依照 lint 訊息修正" if blocked else f"依照分析重寫第 {failed + 1} 版" if failed
                       else f"{model} 在本機寫出 RTL")
                marks.append((x - min(dec, 10), x, 0.8, ch, say, tok))
                waits.append((begin, x, ch, "讀入 lint 訊息" if blocked else "讀入分析結果" if failed else "讀入規格", ""))
                judged = blocked = False
            else:
                waits.append((begin, x, 4 if judged else 3, "模型讀錯誤訊息、推理訊號時序" if judged
                              else "檢查這次修正的效果", tok))
        elif kind == "lint" and e["status"] == "BLOCK":
            blocked = True
            marks.append((x + 0.5, x + 8, 0.9, 3, "Lint 先擋下問題，不必等到模擬", e.get("detail") or ""))
        elif kind == "iteration":
            judged = True
            step = [s for s in story.steps(st, e["id"]) if s.is_sim][int(e["iteration"]) - 1]
            if e["verdict"] == "FAIL":
                failed += 1
                report = step.iter_dir / "evaluator_error_report.txt" if step.iter_dir else None
                why = story.failure(report.read_text(errors="replace")).lines if report and report.exists() else []
                marks.append((x + 0.8, x + 9.5, 0.9, 3, f"第 {e['iteration']} 版沒通過模擬", (why or [""])[0]))
            else:
                marks += [(x + 0.8, x + 11, 0.9, 3, f"第 {e['iteration']} 版通過測試", ""),
                          (x + 11, x + 20, 0.9, 3, "通過驗證的 RTL", "")]
        elif kind == "vivado_start":
            waits.append((x, 1e9, 6, "通過的設計自動送進 Vivado：合成、佈局、繞線", ""))
        elif kind == "vivado_end":
            v = t.get("vivado") or {}
            u, tm = v.get("util") or {}, v.get("timing") or {}
            marks.append((x + 0.8, x + tail, 0.9, 6, f"{v.get('clock_ns')} ns 時序{'達標' if v.get('met') else '未達標'}",
                          f"Fmax {v.get('fmax_mhz') or 0:.0f} MHz · WNS {tm.get('wns')} ns · LUT {u.get('lut', 0):.0f} · FF {u.get('ff', 0):.0f}"))
        current = e["id"] if kind == "task_start" else locals().get("current")

    marks.sort()
    segs: list[dict[str, Any]] = []

    def add(a: float, b: float, rate: float, ch: int, caption: str, note: str) -> None:
        b = min(b, info["d"])
        if b - a > 0.15:
            segs.append({"from": round(a, 2), "to": round(b, 2), "speed": rate, "chapter": ch, "caption": caption,
                         "note": note})

    pos = 0.0
    for i, (a, b, rate, ch, cap, note) in enumerate(marks):
        if i + 1 < len(marks):
            b = min(b, marks[i + 1][0])
        a = max(a, pos)
        if a - pos > 1.5:
            # Split the wait where one activity hands over to the next.
            edges = sorted({pos, a, *(w for s in waits for w in s[:2] if pos + 1.5 < w < a - 1.5)})
            for p, q in zip(edges, edges[1:]):
                w = next((w for w in reversed(waits) if w[0] <= (p + q) / 2 <= w[1]), None)
                rate_ = max(1, round((q - p) / compressed(q - p)))
                add(p, q, rate_, *(w[2:] if w else (segs[-1]["chapter"], segs[-1]["caption"], segs[-1]["note"])))
        elif segs and a > pos:
            segs[-1]["to"] = round(a, 2)
        if b > a:
            add(a, b, rate, ch, cap, note)
            pos = b

    task = next(iter(st["tasks"].values()))
    v, llm = task.get("vivado") or {}, task.get("llm") or {}
    wall = (replay.read_json(run_dir / "live.json").get("length") or (st.get("ended") or 0) - (st.get("started") or 0))
    return {
        "raw": str(raw.resolve()), "run": run_dir.name, "crop": None,
        "title": {"name": "rtlflow", "line": "本機 LLM 自動撰寫、驗證並實作 RTL", "foot": "期末報告",
                  "badges": ["本機部署，不依賴雲端", f"模型 {facts[0]}", " · ".join(facts[1:])]},
        "segments": segs,
        "end": {"line": "從規格到時序達標，全程在一台" + computer + "上自動完成",
                "stats": [[str(len(task.get("iterations") or [])), "版 RTL"], [f"{wall / 60:.1f}", "分鐘，實際總時間"],
                          [f"{(llm.get('completion_tokens') or 0) / 1000:.1f}k", "tokens，本機產生"],
                          [f"{v.get('fmax_mhz') or 0:.0f}", "MHz Fmax"]],
                "foot": "llama.cpp · ACE-RTL · CVDP · cocotb · Vivado"}}


# ---------------------------------------------------------------- pictures

CSS = """
* { margin: 0; box-sizing: border-box; }
body { width: 1920px; height: 1080px; font-family: 'Noto Sans CJK TC'; color: #e8edfa; overflow: hidden; }
.bg { position: absolute; inset: 0; background:
      radial-gradient(1100px 700px at 12% -10%, #23366e 0%, transparent 65%),
      radial-gradient(1000px 800px at 100% 110%, #143f4c 0%, transparent 60%), #070b17; }
"""


def shoot(body: str, css: str, out: Path) -> Path:
    page = out.with_suffix(".html")
    page.write_text(f"<!doctype html><meta charset=utf-8><style>{CSS}{css}</style><body>{body}</body>")
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run(["chromium", "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
                        f"--user-data-dir={profile}", f"--window-size={W},{H}", "--default-background-color=00000000",
                        f"--screenshot={out}", page.as_uri()], check=True, capture_output=True)
    return out


def frame(out: Path, x: int, y: int, w: int, h: int) -> Path:
    """The background with a rounded hole where the recording shows through."""
    hole = (f"url(\"data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' width='{W}' height='{H}'>"
            f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='14'/></svg>\")")
    return shoot(f"<div class='bg'></div><div class='rim'></div>", f"""
        .bg {{ mask: linear-gradient(#000 0 0), {hole}; mask-composite: exclude; }}
        .rim {{ position: absolute; left: {x - 1}px; top: {y - 1}px; width: {w + 2}px; height: {h + 2}px;
                border: 2px solid #3a4c86; border-radius: 15px; }}""", out)


def caption(out: Path, s: dict[str, Any], x: int, y: int, w: int) -> Path:
    e = html.escape
    steps = "".join(f"<i class='{'on' if i == s['chapter'] else 'was' if i < s['chapter'] else ''}'>{e(c)}</i>"
                    for i, c in enumerate(CHAPTERS, 1))
    fast = f"<b class='fast'>▶▶ {s['speed']:g}×</b>" if s["speed"] >= 2 else ""
    return shoot(f"<div class='bar'><div class='say'><p>{e(s['caption'])}</p><small>{e(s['note'])}</small></div>"
                 f"{fast}<div class='steps'>{steps}</div></div>", f"""
        .bar {{ position: absolute; left: {x}px; width: {w}px; top: {y}px; height: {H - y - 8}px; display: flex;
                align-items: center; gap: 28px; }}
        .say {{ flex: 1; min-width: 0; }}
        .say p {{ font-size: 38px; font-weight: 700; line-height: 1.3; white-space: nowrap; }}
        .say small {{ display: block; font-size: 25px; color: #a9b9e4; white-space: nowrap; overflow: hidden;
                      text-overflow: ellipsis; min-height: 32px; }}
        .fast {{ font-size: 32px; color: #070b17; background: #ffc857; border-radius: 10px; padding: 4px 18px; }}
        .steps {{ display: flex; gap: 8px; }}
        .steps i {{ font-style: normal; font-size: 22px; padding: 5px 14px; border-radius: 99px; color: #66759f;
                    border: 1.5px solid #2c3a68; }}
        .steps .was {{ color: #42d392; border-color: #23694f; }}
        .steps .on {{ color: #070b17; background: #3ddbd9; border-color: #3ddbd9; font-weight: 700; }}""", out)


CARD_CSS = """
.c { position: absolute; left: 0; right: 0; text-align: center; }
h1 { font: 700 190px 'Cascadia Mono', 'Adwaita Mono', monospace; letter-spacing: -6px;
     background: linear-gradient(90deg, #5ea1ff, #3ddbd9); -webkit-background-clip: text; color: transparent; }
h2 { font-size: 54px; font-weight: 500; }
.foot { font-size: 30px; color: #8fa0cf; }
.flow { display: flex; justify-content: center; align-items: center; gap: 14px; font-size: 32px; font-weight: 700; }
.flow span { background: #14204a; border: 2px solid #3a4c86; border-radius: 14px; padding: 14px 30px; }
.flow em { font-style: normal; color: #42d392; }
.flow .last { background: #42d392; color: #070b17; border-color: #42d392; }
.badges { display: flex; justify-content: center; gap: 20px; font-size: 32px; }
.badges span { border: 2px solid #3a4c86; border-radius: 99px; padding: 12px 32px; color: #cfdaf7; background: #101a3a; }
.badges .key { background: #3ddbd9; border-color: #3ddbd9; color: #070b17; font-weight: 700; }
.stats { display: flex; justify-content: center; gap: 36px; }
.stats div { width: 350px; padding: 34px 0 30px; border-radius: 22px; background: #101a3acc; border: 2px solid #2c3a68; }
.stats b { display: block; font-size: 92px; line-height: 1.15; color: #3ddbd9; }
.stats small { font-size: 28px; color: #b9c6ea; }
"""


def cards(work: Path, plan: dict[str, Any]) -> tuple[list[Path], list[Path]]:
    """Layers of the title and of the end card; each layer fades in after the one before."""
    e = html.escape
    t, z = plan["title"], plan["end"]
    flow = "<em>→</em>".join(f"<span class='{'last' if i == 5 else ''}'>{c}</span>" for i, c in enumerate(CHAPTERS))
    stats = "".join(f"<div><b>{e(a)}</b><small>{e(b)}</small></div>" for a, b in z["stats"])
    bg = "<div class='bg'></div>"
    badges = "".join(f"<span class='{'key' if i == 0 else ''}'>{e(b)}</span>" for i, b in enumerate(t["badges"]))
    title = [bg, f"<h1 class='c' style='top:150px'>{e(t['name'])}</h1>", f"<h2 class='c' style='top:420px'>{e(t['line'])}</h2>",
             f"<div class='c badges' style='top:560px'>{badges}</div>",
             f"<div class='c flow' style='top:735px'>{flow}</div>", f"<p class='c foot' style='top:925px'>{e(t['foot'])}</p>"]
    end = [bg, f"<h2 class='c' style='top:230px;font-weight:700'>{e(z['line'])}</h2>",
           f"<div class='c stats' style='top:420px'>{stats}</div>", f"<p class='c foot' style='top:810px'>{e(z['foot'])}</p>"]
    return ([shoot(b, CARD_CSS, work / f"title{i}.png") for i, b in enumerate(title)],
            [shoot(b, CARD_CSS, work / f"end{i}.png") for i, b in enumerate(end)])


# ---------------------------------------------------------------- render

ENC = ["-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-r", str(FPS)]


def ff(*args: str) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


def card_clip(layers: list[Path], seconds: float, out: Path) -> Path:
    inputs = [a for p in layers for a in ("-loop", "1", "-framerate", str(FPS), "-t", str(seconds), "-i", str(p))]
    chain, last = [], "0:v"
    for i in range(1, len(layers)):
        chain += [f"[{i}:v]format=rgba,fade=in:st={0.3 + 0.55 * (i - 1):.2f}:d=0.6:alpha=1[l{i}]",
                  f"[{last}][l{i}]overlay[v{i}]"]
        last = f"v{i}"
    chain.append(f"[{last}]fade=in:d=0.4,fade=out:st={seconds - 0.4}:d=0.4,format=yuv420p[v]")
    ff(*inputs, "-filter_complex", ";".join(chain), "-map", "[v]", *ENC, "-t", str(seconds), str(out))
    return out


def render(plan: dict[str, Any], out: Path, only: set[int] | None) -> None:
    raw = Path(plan["raw"])
    info = ffprobe(raw)
    cw, ch, cx, cy = plan.get("crop") or (info["w"], info["h"], 0, 0)
    scale = min(BOX[0] / cw, BOX[1] / ch)
    w, h = round(cw * scale / 2) * 2, round(ch * scale / 2) * 2
    x, y = (W - w) // 2, BOX[2]
    segs = [s for i, s in enumerate(plan["segments"]) if only is None or i in only]
    total = sum((s["to"] - s["from"]) / s["speed"] for s in segs)

    with tempfile.TemporaryDirectory(prefix="rtlflow-cut-") as tmp:
        work = Path(tmp)
        mask = frame(work / "frame.png", x, y, w, h)
        with cf.ThreadPoolExecutor(8) as ex:
            caps = list(ex.map(lambda i: caption(work / f"cap{i}.png", segs[i], x, y + h + 6, w), range(len(segs))))
        starts, t = [], 0.0
        for s in segs:
            starts.append(t)
            t += (s["to"] - s["from"]) / s["speed"]

        def clip(i: int) -> Path:
            s, f = segs[i], work / f"seg{i:03d}.mp4"
            d = (s["to"] - s["from"]) / s["speed"]
            same = i > 0 and segs[i - 1]["caption"] == s["caption"]
            graph = (f"[0:v]crop={cw}:{ch}:{cx}:{cy},setpts=(PTS-STARTPTS)/{s['speed']},fps={FPS},scale={w}:{h}:flags=lanczos,"
                     f"pad={W}:{H}:{x}:{y}:0x070b17,setsar=1[v];[v][1:v]overlay[f];"
                     f"[2:v]format=rgba{'' if same else ',fade=in:d=0.3:alpha=1'}[c];[f][c]overlay[g];"
                     f"color=0x3ddbd9:s={W}x6:r={FPS}[p];"
                     f"[g][p]overlay=x='-{W}+{W}*({starts[i]:.3f}+t)/{total:.3f}':y={H - 6}:shortest=0,format=yuv420p[o]")
            loop = ("-loop", "1", "-framerate", str(FPS), "-i")
            ff("-ss", str(s["from"]), "-t", str(s["to"] - s["from"]), "-i", str(raw), *loop, str(mask), *loop, str(caps[i]),
               "-filter_complex", graph, "-map", "[o]", *ENC, "-t", f"{d:.3f}", str(f))
            return f

        with cf.ThreadPoolExecutor(6) as ex:
            clips = list(ex.map(clip, range(len(segs))))
        if only is None:
            a, b = cards(work, plan)
            clips = [card_clip(a, TITLE_S, work / "title.mp4"), *clips, card_clip(b, END_S, work / "end.mp4")]
        (work / "list.txt").write_text("".join(f"file '{c}'\n" for c in clips))
        ff("-f", "concat", "-safe", "0", "-i", str(work / "list.txt"), "-c", "copy", "-movflags", "+faststart", str(out))
    print(f"{out}  {ffprobe(out)['d']:.0f} s, from {info['d']:.0f} s")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("plan")
    a.add_argument("raw", type=Path)
    a.add_argument("run", nargs="?")
    a.add_argument("--zero", type=float, help="second of the recording at which the run starts")
    a.add_argument("--tail", type=float, default=12, help="seconds of Vivado's results")
    a.add_argument("-o", "--output", type=Path, required=True)
    r = sub.add_parser("render")
    r.add_argument("plan", type=Path)
    r.add_argument("--only", help="segment numbers, for a quick look")
    r.add_argument("-o", "--output", type=Path, required=True)
    n = p.parse_args()
    if n.cmd == "plan":
        plan = make_plan(n.raw, n.run, n.zero, n.tail)
        n.output.write_text(json.dumps(plan, ensure_ascii=False, indent=1))
        out = 0.0
        for i, s in enumerate(plan["segments"]):
            print(f"{i:2} {s['from']:7.1f}-{s['to']:7.1f}  {s['speed']:>4g}×  {out:5.1f}  {s['caption']}  | {s['note']}")
            out += (s["to"] - s["from"]) / s["speed"]
        print(f"{n.output}: {out:.0f} s + title {TITLE_S} s + end {END_S} s")
        return 0
    render(json.loads(n.plan.read_text()), n.output, {int(i) for i in n.only.split(",")} if n.only else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
