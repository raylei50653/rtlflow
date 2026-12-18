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
import platform
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from rtlflow import config, events, replay
from rtlflow import state as state_mod
from rtlflow.__main__ import _run_dir
from rtlflow.tui import data, story

W, H, FPS = 1920, 1080, 30
BOX = (1560, 884, 66)  # largest size of the recording and its distance from the top
LEFT, PANEL = 36, (1620, 264)  # x of the recording; x and width of the list of automatic steps beside it
BAR = 40               # height of the window's title bar, above the recording
WIN_FONTS = "file:///mnt/c/Windows/Fonts"
PAPER, INK = "f6f1e6", "1f3a5f"  # background, and the colour of titles and progress
COMMAND = ".venv/bin/rtlflow tui --follow"
TITLE_S, FLOW_S, PPA_S, END_S = 8, 10, 12, 9  # seconds
REJECTED = {"vivado": "通過", "lint": "Lint 沒過，淘汰", "interface": "改了埠或參數，淘汰", "duplicate": "和之前的版本相同，淘汰",
            "sim": "測試平台沒過，淘汰", "differs": "輸出和原版不同，淘汰", "error": "回答裡沒有完整的 RTL，淘汰"}  # optimize.verify


def term_font(style: str) -> Path | None:
    """The font of the Windows Terminal window, if it is installed."""
    return next(Path("/mnt/c").glob(
        f"Users/*/AppData/Local/Microsoft/Windows/Fonts/JetBrainsMonoNLNerdFontMono-{style}.ttf"), None)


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
    release = platform.freedesktop_os_release().get("NAME", "Linux")
    wsl = "WSL2" in platform.release()
    facts = [f"{model}（{quant[0]} 量化）" if quant else model, "llama.cpp", *([gpu] if gpu else [])]

    marks: list[tuple[float, float, float, str, str]] = []   # start, end, rate, caption, note
    waits: list[tuple[float, float, str, str]] = []          # what is going on between them
    steps: list[dict[str, Any]] = []                         # what the flow did by itself, in order

    def begin(name: str, ts: float, x: float) -> None:
        steps.append({"name": name, "at": round(x, 2), "done": None, "ok": True, "note": "", "ts": ts})

    def close(x: float) -> None:
        """End the waits that last until something else happens."""
        waits[:] = [(a, x if b == 1e9 else b, *rest) for a, b, *rest in waits]

    def finish(name: str, ts: float, x: float, note: str = "", ok: bool = True) -> None:
        if not steps or steps[-1]["done"] is not None:
            begin(name, ts, x)
        s = steps[-1]
        s.update(done=round(x, 2), ok=ok, note=note or f"{ts - s['ts']:.0f} 秒")

    live = not replay.is_replay(run_dir.name)
    n_variants = next((e["variants"] for e in evs if e["type"] == "opt_start"), 0)
    load = max(0.0, evs[0]["ts"] - st["started"]) if live else 0  # llama-server starting
    marks.append((0, max(0.2, zero - load), 1, "人只做一件事：選題目，按下 Start",
                  "之後每一步由程式自動接續，畫面也會自己跟著切換"))
    if load > 3:
        waits.append((zero - load, zero, "自動啟動本機模型", f"{model} 載入這台{computer}的記憶體與顯示卡"))
        begin("啟動模型", st["started"], zero - load)
        finish("", evs[0]["ts"], zero)
    failed, role, judged, blocked, current = 0, None, False, False, ""  # judged: the newest candidate has its verdict
    opt: dict[str, Any] = {}  # the search for a better FOM: best so far, the round, and its variants' verdicts
    num = lambda f: f"{f:,.0f}" if f >= 100 else f"{f:.1f}"  # noqa: E731
    for i, e in enumerate(evs):
        x, kind = at(e["ts"]), e["type"]
        t = st["tasks"].get(e.get("id") or "", {})
        if kind == "task_start":
            failed, role, judged, blocked, current = 0, None, False, False, e["id"]
            marks.append((x, x + 6.5, 0.85, "自動讀入題目的規格", "生成時只給模型題目，不給測試平台"))
        elif kind == "opt_start":
            close(x)
            waits.append((x, 1e9, "自動優化：先重跑原版的模擬，當作比較基準", "時序達標之後，接著讓模型提高 FOM"))
            opt = {"best": e["fom"], "round": 0, "since": x, "verdicts": {}, "open": True}
        elif opt and kind == "llm_start":
            if opt["open"]:  # the first call of a round asks for ideas
                close(x)
                opt.update(round=opt["round"] + 1, since=x, verdicts={}, open=False, calls=0)
                begin(f"第 {opt['round']} 輪改寫", e["ts"], x)
            opt["calls"] += 1
        elif opt and kind == "llm_end":
            r, n = opt["round"], len(opt["verdicts"]) + 1
            waits.append((x - e["seconds"] / side.get("speed", 1), x, *(
                (f"第 {r} 輪優化：模型看 Vivado 量測結果，想出改寫方向", "以目前最好的版本為起點") if opt["calls"] == 1
                else (f"第 {r} 輪優化：模型寫出第 {n} 個改寫版", f"{e.get('completion_tokens') or 0:,} tokens · {e['seconds']:.0f} 秒"))))
            opt["since"] = x
        elif kind == "opt_variant":
            # A verdict after Vivado, or before it: an error can be either.
            measured = lambda v: v["verdict"] == "measured" or (  # noqa: E731
                v["verdict"] == "error" and opt["verdicts"].get(v["variant"], {}).get("verdict") == "vivado")
            measuring = measured(e)
            opt["verdicts"][e["variant"]] = e
            if not measuring:
                waits.append((opt["since"], x, f"改寫版 {e['variant']} 自動檢查：Lint、模擬、與原版逐拍比對",
                              "模擬一直等不到結果，自動停掉並淘汰" if "no result after" in e["detail"]
                              else REJECTED.get(e["verdict"], "沒過，淘汰")))
            more = next((n for n in evs[i + 1:] if n["type"] in ("opt_variant", "opt_end", "llm_start")), None)
            ready = [v for v in opt["verdicts"].values() if v["verdict"] == "vivado"]
            out = [v for v in opt["verdicts"].values() if v["verdict"] not in ("vivado", "measured")]
            last = more is None or more["type"] != "opt_variant" or measured(more) != measuring
            if not measuring and last and (more is None or more["type"] != "llm_start" or len(opt["verdicts"]) >= n_variants):
                finish("", e["ts"], x, f"{len(ready)}/{len(opt['verdicts'])} 通過", bool(ready))
                marks.append((x + 0.5, x + 6.5, 0.9, f"先過測試才量測：{len(ready)} 個通過，{len(out)} 個淘汰" if out else "改寫版全部通過測試", ""))
                if ready:
                    begin(f"第 {opt['round']} 輪量測", e["ts"], x)
                    waits.append((x, 1e9, "通過的版本自動送進 Vivado 量測", ""))
                opt["open"] = True
            elif measuring and last:
                top = max([v["fom"] or 0 for v in opt["verdicts"].values()])
                better = top > opt["best"] * 1.01
                finish("", e["ts"], x, f"FOM {num(top)}", better)
                marks.append((x + 0.5, x + 8.5, 0.9, f"第 {opt['round']} 輪：FOM {num(opt['best'])} → {num(top)}" if better
                              else f"第 {opt['round']} 輪沒有更好，保留原本的版本", ""))
                opt.update(best=max(top, opt["best"]), open=True)
        elif kind == "opt_end":
            close(x)
            gain = (e["fom"] or 0) / e["base_fom"]
            marks.append((x + 8.5 if opt["verdicts"] else x + 0.5, x + tail + 6, 0.9, *(
                (f"自動優化完成：FOM {num(e['base_fom'])} → {num(e['fom'])}", f"提升 {gain:.2f} 倍") if e["best"] != "original"
                else ("自動優化完成：改寫版都沒有更好，保留原本的設計", "只採用通過驗證、而且量測後確實更好的版本"))))
        elif kind == "llm_start":
            if e["role"] == "generator":
                if role not in (None, "generator") and judged and failed:
                    finish("分析原因", e["ts"], x)
                    sims = [s for s in story.steps(st, current) if s.is_sim]
                    if story.reflection(sims[failed - 1])[1]:
                        marks += [(x + 0.8, x + 8, 0.8, "模型自己找出失敗的原因", ""),
                                  (x + 8, x + 16.5, 0.8, "並決定怎麼改", "")]
                begin("依訊息修正" if blocked else f"寫第 {failed + 1} 版", e["ts"], x)
            elif judged and (not steps or steps[-1]["done"] is not None):
                begin("分析原因", e["ts"], x)
            role = e["role"]
        elif kind == "llm_end":
            dec = (e.get("completion_tokens") or 0) / (e.get("decode_tps") or 60) / side.get("speed", 1)
            x0 = x - e["seconds"] / side.get("speed", 1)
            tok = f"{e.get('completion_tokens') or 0:,} tokens · {e['seconds']:.0f} 秒"
            if e["role"] == "generator":
                say = ("模型依照 lint 訊息自動修正" if blocked else f"模型依照分析，自動重寫第 {failed + 1} 版" if failed
                       else "模型自動寫出第 1 版 RTL")
                marks.append((x - min(dec, 10), x, 0.8, say, tok))
                waits.append((x0, x, "Lint 訊息自動退回給模型" if blocked else "分析結果自動送回，準備重寫" if failed
                              else "模型讀入規格", ""))
                finish("", e["ts"], x)
                judged = blocked = False
            else:
                waits.append((x0, x, "失敗訊息自動交給模型分析" if judged else "自動重跑模擬，並由模型確認修正效果", tok))
        elif kind == "lint":
            blocked = e["status"] == "BLOCK"
            finish("Lint 檢查", e["ts"], x, "沒過" if blocked else "通過", not blocked)
            if blocked:
                marks.append((x + 0.5, x + 8, 0.9, "寫完自動檢查：Lint 擋下問題", e.get("detail") or ""))
            else:
                begin("模擬測試", e["ts"], x)
        elif kind == "iteration":
            judged = True
            ok = e["verdict"] != "FAIL"
            finish("模擬測試", e["ts"], x, "通過" if ok else "沒過", ok)
            step = [s for s in story.steps(st, e["id"]) if s.is_sim][int(e["iteration"]) - 1]
            if not ok:
                failed += 1
                report = step.iter_dir / "evaluator_error_report.txt" if step.iter_dir else None
                why = story.failure(report.read_text(errors="replace")).lines if report and report.exists() else []
                marks.append((x + 0.8, x + 9.5, 0.9, f"自動跑模擬：第 {e['iteration']} 版沒通過", (why or [""])[0]))
            else:
                marks += [(x + 0.8, x + 11, 0.9, f"第 {e['iteration']} 版通過測試", ""),
                          (x + 11, x + 20, 0.9, "通過驗證的 RTL", "")]
        elif kind == "vivado_start":
            begin("Vivado", e["ts"], x)
            waits.append((x, 1e9, "通過後自動送進 Vivado：合成、佈局、繞線", ""))
        elif kind == "vivado_end":
            v = t.get("vivado") or {}
            u, tm = v.get("util") or {}, v.get("timing") or {}
            finish("Vivado", e["ts"], x, "達標" if v.get("met") else "未達標", bool(v.get("met")))
            marks.append((x + 0.8, x + tail, 0.9, f"{v.get('clock_ns')} ns 時序{'達標' if v.get('met') else '未達標'}",
                          f"Fmax {v.get('fmax_mhz') or 0:.0f} MHz · WNS {tm.get('wns')} ns · LUT {u.get('lut', 0):.0f} · FF {u.get('ff', 0):.0f}"))

    marks.sort()
    segs: list[dict[str, Any]] = []

    def add(a: float, b: float, rate: float, caption: str, note: str) -> None:
        b = min(b, info["d"])
        if b - a > 0.15:
            segs.append({"from": round(a, 2), "to": round(b, 2), "speed": rate, "caption": caption, "note": note})

    pos = 0.0
    for i, (a, b, rate, cap, note) in enumerate(marks):
        if i + 1 < len(marks):
            b = min(b, marks[i + 1][0])
        a = max(a, pos)
        if a - pos > 1.5:
            # Split the wait where one activity hands over to the next.
            edges = sorted({pos, a, *(w for s in waits for w in s[:2] if pos + 1.5 < w < a - 1.5)})
            for p, q in zip(edges, edges[1:]):
                w = next((w for w in reversed(waits) if w[0] <= (p + q) / 2 <= w[1]), None)
                rate_ = max(1, round((q - p) / compressed(q - p)))
                add(p, q, rate_, *(w[2:] if w else (segs[-1]["caption"], segs[-1]["note"])))
        elif segs and a > pos:
            segs[-1]["to"] = round(a, 2)
        if b > a:
            add(a, b, rate, cap, note)
            pos = b

    task = next(iter(st["tasks"].values()))
    v = task.get("vivado") or {}
    wall = (replay.read_json(run_dir / "live.json").get("length") or (st.get("ended") or 0) - (st.get("started") or 0))
    return {
        "raw": str(raw.resolve()), "run": run_dir.name, "crop": None, "tab": COMMAND.split()[0],
        "shell": {"caption": "在終端機啟動 rtlflow", "note": (f"Windows 上的 WSL2（{release}）" if wsl else release)
                  + "，全程在本機執行，不依賴雲端", "lines": [
            {"tab": "~", "cwd": "~", "type": f"cd {config.ROOT.relative_to(Path.home())}"},
            {"tab": f"..{str(Path('~') / config.ROOT.relative_to(Path.home()))[-13:]}", "cwd": config.ROOT.name,
             "branch": "demo-prep", "type": COMMAND, "wait": 0.6}]},
        "title": {"name": "rtlflow", "line": "本機 LLM 自動撰寫、驗證並實作 RTL", "over": "期末報告", "foot": "",
                  "facts": [["執行環境", f"本機{' WSL2 ' if wsl else ''}部署，不依賴雲端"], ["使用模型", facts[0]], ["推論與硬體", " · ".join(facts[1:])]]},
        "flow": {"optimize": bool(n_variants)},
        "auto": {"steps": [{k: v for k, v in s.items() if k != "ts"} for s in steps], "start": round(zero - load, 2),
                 "end": round(zero - load + wall, 2) if live else None},  # None: a replay's clock is not real time
        "segments": segs,
        "end": {"line": "按一次 Start，自動做到時序達標",
                "stats": [["0", "次中途人工操作"], [str(len(task.get("iterations") or [])), "版 RTL，自動修正"],
                          [f"{wall / 60:.1f}", "分鐘，實際總時間"],
                          [f"{v.get('fmax_mhz') or 0:.0f}", "MHz Fmax"]],
                "foot": "llama.cpp · ACE-RTL · CVDP · cocotb · Vivado"}}


# ---------------------------------------------------------------- pictures

CSS = f"""
* {{ margin: 0; box-sizing: border-box; }}
body {{ width: 1920px; height: 1080px; font-family: 'Noto Sans CJK TC'; color: #26303d; overflow: hidden; }}
.bg {{ position: absolute; inset: 0; background: #{PAPER}; }}
"""


def shoot(body: str, css: str, out: Path) -> Path:
    page = out.with_suffix(".html")
    page.write_text(f"<!doctype html><meta charset=utf-8><style>{CSS}{css}</style><body>{body}</body>")
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run(["chromium", "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
                        f"--user-data-dir={profile}", f"--window-size={W},{H}", "--default-background-color=00000000",
                        f"--screenshot={out}", page.as_uri()], check=True, capture_output=True)
    return out


ARCH = ("<svg viewBox='0 0 24 24'><path fill='#1793d1' d='M11.39.605C10.376 3.092 9.764 4.72 8.635 7.132c.693.734 1.543 1.589 "
        "2.923 2.554-1.484-.61-2.496-1.224-3.252-1.86C6.86 10.842 4.596 15.138 0 23.395c3.612-2.085 6.412-3.37 9.021-3.862a6.61 "
        "6.61 0 01-.171-1.547l.003-.115c.058-2.315 1.261-4.095 2.687-3.973 1.426.12 2.534 2.096 2.478 4.409a6.52 6.52 0 "
        "01-.146 1.243c2.58.505 5.352 1.787 8.914 3.844-.702-1.293-1.33-2.459-1.929-3.57-.943-.73-1.926-1.682-3.933-2.713 "
        "1.38.359 2.367.772 3.137 1.234-6.09-11.334-6.582-12.84-8.67-17.74z'/></svg>")


def icon(path: str) -> str:
    return f"<svg viewBox='0 0 12 12' fill='none' stroke='#fff' stroke-width='1.1'><path d='{path}'/></svg>"


def frame(out: Path, x: int, y: int, w: int, h: int, tab: str) -> Path:
    """Paper, and on it a Windows Terminal window with a hole where the recording shows through."""
    r = 10
    path = f"M{x} {y}H{x + w}V{y + h - r}a{r} {r} 0 0 1 -{r} {r}H{x + r}a{r} {r} 0 0 1 -{r} -{r}Z"
    hole = (f"url(\"data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' width='{W}' height='{H}'>"
            f"<path d='{path}'/></svg>\")")
    cross = icon("M1 1L11 11M11 1L1 11")
    bar = (f"<div class='tab'>{ARCH}<span>{html.escape(tab)}</span>{cross}</div>{icon('M6 0V12M0 6H12')}<u></u>"
           f"{icon('M1 4L6 9L11 4')}<s></s>{icon('M0 6H12')}{icon('M1 3H9V11H1ZM3 3V1H11V9H9')}{cross}")
    return shoot(f"<div class='all'><div class='bg'></div><div class='win'></div><div class='top'>{bar}</div>"
                 "<div class='track'></div></div>", f"""
        @font-face {{ font-family: SegoeSb; src: url({WIN_FONTS}/seguisb.ttf); }}
        .all {{ position: absolute; inset: 0; mask: linear-gradient(#000 0 0), {hole}; mask-composite: exclude; }}
        .win {{ position: absolute; left: {x}px; top: {y - BAR}px; width: {w}px; height: {h + BAR}px; border-radius: {r}px;
                box-shadow: 0 0 0 1px #4a4a4a, 0 18px 44px #3b2f1a5a, 0 4px 12px #3b2f1a40; }}
        .top {{ position: absolute; left: {x}px; top: {y - BAR}px; width: {w}px; height: {BAR}px; background: #2e2e2e;
                border-radius: {r}px {r}px 0 0; display: flex; align-items: center; padding: 0 22px 0 10px; }}
        .top > svg {{ width: 13px; height: 13px; margin: 0 14px; }}
        .top u {{ width: 1px; height: 24px; background: #454545; }}
        .top s {{ flex: 1; }}
        .top s ~ svg {{ margin: 0 0 0 42px; }}
        .tab {{ align-self: flex-end; width: 300px; height: {BAR - 4}px; margin-right: 8px; padding: 0 16px 0 12px;
                background: #1f1f1f; border-radius: 8px 8px 0 0; display: flex; align-items: center; gap: 12px; }}
        .tab svg:first-child {{ width: 18px; height: 18px; }}
        .tab svg:last-child {{ width: 11px; height: 11px; }}
        .tab span {{ flex: 1; font: 15.5px SegoeSb, 'Noto Sans CJK TC'; color: #fff; white-space: nowrap; overflow: hidden; }}
        .track {{ position: absolute; left: 0; right: 0; bottom: 0; height: 6px; background: #e3dac6; }}""", out)


def shell_clips(work: Path, lines: list[dict[str, Any]], w: int, h: int) -> list[tuple[Path, float]]:
    """Commands being typed at a zsh prompt, one clip per line; the last one ends on the empty line after Enter."""
    e = html.escape
    font = term_font("Regular")
    face = f"@font-face {{ font-family: Term; src: url('{font.as_uri()}'); }}" if font else ""
    css = f"""{face}
        body {{ background: #1f1f1f; }}
        pre {{ font: {w / 120 / 0.6:.3f}px/{h / 34:.3f}px Term, 'Cascadia Mono', monospace; color: #ccc; padding: 10px 12px; }}
        .g {{ color: #23d18b; }} .c {{ color: #29b8db; }} .b {{ color: #3b8eea; }} .r {{ color: #f14c4c; }}
        .cur {{ border-left: 2px solid #fff; margin-right: -2px; }}"""

    def prompt(line: dict[str, Any]) -> str:
        git = f" <span class=b>git:(</span><span class=r>{e(line['branch'])}</span><span class=b>)</span>" if line.get("branch") else ""
        return f"<span class=g>➜</span>  <span class=c>{e(line['cwd'])}</span>{git} "

    cur, jobs, shots = "<span class=cur></span>", [], []
    above = ""
    for n, line in enumerate(lines):
        text, frames = line["type"], []
        for k in range(len(text) + 1):
            pause = line.get("wait", 0.8) if k == 0 else 0.55 if k == len(text) else 0.045 + 0.02 * ((k * 7) % 4)
            frames.append((above + prompt(line) + e(text[:k]) + cur, pause))
        above += prompt(line) + e(text) + "\n"
        if n == len(lines) - 1:
            frames.append((above + cur, 0.5))
        shots.append([(work / f"sh{n}_{k:03d}.png", pause) for k, (_, pause) in enumerate(frames)])
        jobs += [(f"<pre>{body}</pre>", path) for (body, _), (path, _) in zip(frames, shots[-1])]
    with cf.ThreadPoolExecutor(10) as ex:
        list(ex.map(lambda j: shoot(j[0], css, j[1]), jobs))
    out = []
    for n, frames in enumerate(shots):
        lst, clip = work / f"sh{n}.txt", work / f"sh{n}.mp4"
        lst.write_text("".join(f"file '{f}'\nduration {d:.3f}\n" for f, d in frames) + f"file '{frames[-1][0]}'\n")
        d = sum(d for _, d in frames)
        ff("-f", "concat", "-safe", "0", "-i", str(lst), "-vf", f"crop={w}:{h}:0:0,fps={FPS}", "-t", f"{d:.3f}",
           "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", str(clip))
        out.append((clip, d))
    return out


def caption(out: Path, s: dict[str, Any], x: int, y: int, w: int) -> Path:
    e = html.escape
    fast = f"<b class='fast'>▶▶ {s['speed']:g}×</b>" if s["speed"] >= 2 else ""
    return shoot(f"<div class='bar'><div class='say'><p>{e(s['caption'])}</p><small>{e(s['note'])}</small></div>"
                 f"{fast}</div>", f"""
        .bar {{ position: absolute; left: {x}px; width: {w}px; top: {y}px; height: {H - y - 12}px; display: flex;
                align-items: center; gap: 28px; }}
        .say {{ flex: 1; min-width: 0; }}
        .say p {{ font-size: 38px; font-weight: 700; line-height: 1.3; white-space: nowrap; color: #{INK}; }}
        .say small {{ display: block; font-size: 25px; color: #5d6470; white-space: nowrap; overflow: hidden;
                      text-overflow: ellipsis; min-height: 36px; }}
        .fast {{ font-size: 30px; color: #fff; background: #c2702a; border-radius: 8px; padding: 4px 18px; }}""", out)


ROWS = 11  # steps that fit beside the recording


def panel(out: Path, steps: list[dict[str, Any]], at: float, y: int, h: int) -> Path:
    """The steps the flow has taken by itself up to this second of the recording; render() adds the running clock."""
    e, rows = html.escape, ""
    for s in [s for s in steps if s["at"] <= at][-ROWS:]:
        done = s["done"] is not None and s["done"] <= at
        cls, mark = ("now", "") if not done else ("ok", "✓") if s["ok"] else ("bad", "✕")
        rows += f"<li class='{cls}'><i>{mark}</i>{e(s['name'])}<small>{e(s['note']) if done else '執行中'}</small></li>"
    started = bool(rows)
    x, w = PANEL
    return shoot(f"<div class='p'><h3>自動流程</h3><ul>{rows or '<p>等待按下 Start</p>'}</ul><div class='b'>"
                 f"<small>實際經過時間</small><div class='clock'></div><small>Start 後人工操作</small>"
                 f"<b>{'0 次' if started else '–'}</b></div></div>", f"""
        .p {{ position: absolute; left: {x}px; top: {y}px; width: {w}px; height: {h}px; background: #fffdf8; border-radius: 10px;
              border: 1.5px solid #d9cdb0; border-top: 6px solid #{INK}; padding: 14px 16px; }}
        h3 {{ font-size: 27px; color: #{INK}; margin-bottom: 10px; }}
        ul {{ list-style: none; padding: 0; position: relative; }}
        ul p {{ font-size: 22px; color: #8a7d5e; padding: 8px 0; }}
        li {{ height: 52px; display: flex; align-items: center; gap: 10px; font-size: 23px; font-weight: 700; white-space: nowrap;
              position: relative; margin: 0 -8px; padding: 0 8px; border-radius: 8px; }}
        li + li::before {{ content: ''; position: absolute; left: 20px; top: -13px; height: 26px; width: 2px; background: #cfc3a5; }}
        li i {{ width: 26px; height: 26px; border-radius: 50%; color: #fff; font: 700 17px/26px 'Noto Sans CJK TC', 'DejaVu Sans';
                text-align: center; position: relative; }}
        li small {{ margin-left: auto; font-size: 20px; font-weight: 400; color: #6d6652; }}
        .ok i {{ background: #2f8f63; }}
        .bad i {{ background: #c8402f; }} .bad small {{ color: #c8402f; font-weight: 700; }}
        .now {{ background: #fbe9d3; }} .now i {{ background: #c2702a; }} .now small {{ color: #c2702a; }}
        .b {{ position: absolute; left: 16px; right: 16px; bottom: 12px; border-top: 1.5px solid #d9cdb0; padding-top: 12px; }}
        .b small {{ display: block; font-size: 20px; color: #6d6652; }}
        .b .clock {{ height: 64px; }}
        .b b {{ font-size: 42px; line-height: 1.25; color: #{INK}; }}""", out)


CARD_CSS = f"""
.c {{ position: absolute; left: 0; right: 0; text-align: center; }}
h1 {{ font: 700 170px 'Cascadia Mono', 'Adwaita Mono', monospace; letter-spacing: -5px; color: #{INK}; }}
h2 {{ font-family: 'Noto Serif CJK TC'; font-size: 56px; font-weight: 700; color: #26303d; }}
.over {{ font-family: 'Noto Serif CJK TC'; font-size: 36px; color: #7a6a48; letter-spacing: 12px; text-indent: 12px; }}
.foot {{ font-size: 30px; color: #6d6652; }}
.rule {{ position: absolute; left: 810px; width: 300px; height: 3px; background: #c2702a; }}
.facts {{ display: flex; justify-content: center; }}
.facts div {{ padding: 4px 42px; border-left: 2px solid #d9cdb0; }}
.facts div:first-child {{ border-left: 0; }}
.facts small {{ display: block; font-size: 25px; color: #8a7d5e; margin-bottom: 4px; }}
.facts b {{ font-size: 33px; font-weight: 700; color: #26303d; }}
.sub {{ font-size: 32px; color: #5d6470; }}
.box {{ position: absolute; width: 240px; height: 132px; border-radius: 10px; background: #fffdf8; border: 2.5px solid #{INK};
        display: flex; flex-direction: column; align-items: center; justify-content: center; font-size: 36px; font-weight: 700;
        color: #{INK}; }}
.box small {{ font-size: 24px; font-weight: 400; color: #5d6470; }}
.box.me {{ background: #c2702a; border-color: #c2702a; color: #fff; }} .box.me small {{ color: #fff; }}
.box.last {{ background: #{INK}; color: #fff; }} .box.last small {{ color: #d5dcec; }}
.zone {{ position: absolute; border: 3px dashed #b9a97f; border-radius: 18px; }}
.zone b {{ position: absolute; left: 28px; top: -21px; padding: 0 14px; background: #{PAPER}; font-size: 28px; color: #7a6a48; }}
.lab {{ position: absolute; width: 300px; text-align: center; font-size: 25px; font-weight: 700; }}
table {{ margin: 0 auto; border-collapse: collapse; font-size: 33px; }}
th, td {{ padding: 13px 40px; text-align: right; border-bottom: 1.5px solid #ddd3bb; }}
th {{ font-size: 28px; color: #6d6652; border-bottom: 3px solid #{INK}; }}
th small {{ display: block; font-size: 22px; font-weight: 400; }}
td:first-child, th:first-child {{ text-align: left; font-weight: 700; }}
td small {{ font-size: 24px; font-weight: 400; color: #6d6652; margin-left: 10px; }}
td:last-child {{ font-weight: 700; color: #{INK}; }}
td:nth-child(4) {{ color: #2f7d5b; }}
td.same {{ color: #8a8170; font-weight: 400; }}
tr.fom td {{ border-bottom: 0; background: #ece3cc; }}
.stats {{ display: flex; justify-content: center; gap: 32px; }}
.stats div {{ width: 350px; padding: 32px 0 28px; border-radius: 10px; background: #fffdf8; border: 1.5px solid #d9cdb0;
              border-top: 6px solid #{INK}; }}
.stats b {{ display: block; font-size: 92px; line-height: 1.15; color: #{INK}; }}
.stats small {{ font-size: 28px; color: #5d6470; }}
"""


def flow_layers(optimize: bool = False) -> list[str]:
    """The workflow: one thing a person does, and everything that follows from it."""
    def box(x: int, y: int, name: str, by: str, cls: str = "") -> str:
        return f"<div class='box {cls}' style='left:{x}px;top:{y}px'>{name}<small>{by}</small></div>"

    def arrow(path: str, head: str, colour: str, label: str = "", lx: int = 0, ly: int = 0) -> str:
        text = f"<div class='lab' style='left:{lx - 150}px;top:{ly}px;color:{colour}'>{label}</div>" if label else ""
        return (f"<svg width='{W}' height='{H}' style='position:absolute;left:0;top:0'><path d='{path}' fill='none' stroke='{colour}' "
                f"stroke-width='4'/><path d='{head}' fill='{colour}'/></svg>{text}")

    def right(x: int, to: int, label: str = "") -> str:
        return arrow(f"M{x} 506H{to - 14}", f"M{to} 506l-18 -10v20z", ok, label, (x + to) // 2, 458)

    ok, bad = "#2f7d5b", "#c8402f"
    return [
        "<div class='bg'></div><h2 class='c' style='top:90px'>按一次 Start，之後全部自動</h2>"
        "<p class='c sub' style='top:190px'>每一步做完就觸發下一步；沒過，就帶著錯誤訊息自動退回去改</p>",
        box(70, 440, "按 Start", "唯一的人工步驟", "me"),
        "<div class='zone' style='left:385px;top:310px;width:1475px;height:580px'><b>rtlflow 自動執行</b></div>"
        + right(310, 440) + box(440, 440, "寫 RTL", "本機 LLM"),
        right(680, 805) + box(805, 440, "Lint 檢查", "Verilator"),
        arrow("M925 440V372H600V424", "M600 440l-10 -18h20z", bad, "沒過，退回修正", 762, 332),
        right(1045, 1170, "通過") + box(1170, 440, "模擬測試", "cocotb"),
        arrow("M1290 572V766H1061", "M1045 766l18 -10v20z", bad, "沒過", 1340, 650) + box(805, 700, "分析原因", "本機 LLM")
        + arrow("M805 766H560V588", "M560 572l-10 18h20z", bad, "照分析重寫", 660, 782),
        right(1410, 1535, "通過") + box(1535, 440, "FPGA 實作", "Vivado", "" if optimize else "last")
        + f"<div class='lab' style='left:{1355 if optimize else 1505}px;top:{600 if optimize else 590}px;color:#5d6470;"
          "font-weight:400'>面積、時序、功耗報告</div>"] + ([
        arrow("M1655 572V686", "M1655 700l-10 -18h20z", ok) + box(1535, 700, "優化 FOM", "本機 LLM ＋ Vivado", "last")
        + "<div class='lab' style='left:1405px;top:845px;width:500px;color:#5d6470;font-weight:400'>"
          "改寫、驗證、量測，只留更好的</div>"] if optimize else [])


def cards(work: Path, plan: dict[str, Any]) -> dict[str, list[Path]]:
    """Layers of each full-page card; each layer fades in after the one before."""
    e = html.escape
    t, z = plan["title"], plan["end"]
    stats = "".join(f"<div><b>{e(a)}</b><small>{e(b)}</small></div>" for a, b in z["stats"])
    facts = "".join(f"<div><small>{e(a)}</small><b>{e(b)}</b></div>" for a, b in t["facts"])
    bg = "<div class='bg'></div>"
    pages = {
        "title": [f"{bg}<p class='c over' style='top:190px'>{e(t['over'])}</p>",
                  f"<h1 class='c' style='top:265px'>{e(t['name'])}</h1>",
                  f"<h2 class='c' style='top:500px'>{e(t['line'])}</h2><div class='rule' style='top:620px'></div>",
                  f"<div class='c facts' style='top:680px'>{facts}</div>", f"<p class='c foot' style='top:880px'>{e(t['foot'])}</p>"],
        "end": [bg, f"<h2 class='c' style='top:220px'>{e(z['line'])}</h2><div class='rule' style='top:345px'></div>",
                f"<div class='c stats' style='top:430px'>{stats}</div>", f"<p class='c foot' style='top:820px'>{e(z['foot'])}</p>"
                + (f"<p class='c foot' style='top:875px;font-size:22px'>{e(z['credit'])}</p>" if z.get("credit") else "")]}
    if plan.get("flow"):
        pages["flow"] = flow_layers(isinstance(plan["flow"], dict) and plan["flow"].get("optimize"))
    if p := plan.get("ppa"):
        head = "".join(f"<th>{e(a)}<small>{e(b)}</small></th>" for a, b in p["columns"])
        rows = "".join(f"<tr class='{'fom' if r[0].startswith('FOM') else ''}'><td>{e(r[0])}<small>{e(r[1])}</small></td>"
                       # a cell is "text", or ["text", "same"] for a change that is not an improvement
                       + "".join(f"<td class='{c[1]}'>{e(c[0])}</td>" if isinstance(c, list) else f"<td>{e(c)}</td>"
                                 for c in r[2:]) + "</tr>" for r in p["rows"])
        pages["ppa"] = [f"{bg}<h2 class='c' style='top:80px'>{e(p['line'])}</h2><p class='c sub' style='top:175px'>{e(p['sub'])}</p>",
                        f"<div class='c' style='top:260px'><table>{f'<tr><th></th>{head}</tr>' if head else ''}{rows}</table></div>",
                        "<div class='c foot' style='top:890px;font-size:25px;line-height:1.6'>"
                        + "<br>".join(map(e, p["foot"])) + "</div>"]
    return {k: [shoot(b, CARD_CSS, work / f"{k}{i}.png") for i, b in enumerate(v)] for k, v in pages.items()}


# ---------------------------------------------------------------- render

ENC = ["-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-r", str(FPS),
       "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
YUV = "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"  # everything before it is composed in RGB


def ff(*args: str) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


def card_clip(layers: list[Path], seconds: float, out: Path) -> Path:
    inputs = [a for p in layers for a in ("-loop", "1", "-framerate", str(FPS), "-t", str(seconds), "-i", str(p))]
    chain, last = [], "0:v"
    for i in range(1, len(layers)):
        chain += [f"[{i}:v]format=rgba,fade=in:st={0.3 + 0.55 * (i - 1):.2f}:d=0.6:alpha=1[l{i}]",
                  f"[{last}][l{i}]overlay=format=gbrp[v{i}]"]
        last = f"v{i}"
    chain.append(f"[{last}]fade=in:d=0.4:c=0x{PAPER},fade=out:st={seconds - 0.4}:d=0.4:c=0x{PAPER},{YUV}[v]")
    ff(*inputs, "-filter_complex", ";".join(chain), "-map", "[v]", *ENC, "-t", str(seconds), str(out))
    return out


def render(plan: dict[str, Any], out: Path, only: set[int] | None) -> None:
    raw = Path(plan["raw"])
    info = ffprobe(raw)
    cw, ch, cx, cy = plan.get("crop") or (info["w"], info["h"], 0, 0)
    scale = min(BOX[0] / cw, BOX[1] / ch)
    w, h = round(cw * scale / 2) * 2, round(ch * scale / 2) * 2
    x, y = LEFT, BOX[2]
    segs = [{"raw": raw, "crop": f"crop={cw}:{ch}:{cx}:{cy},", "tab": plan["tab"], **s}
            for i, s in enumerate(plan["segments"]) if only is None or i in only]

    with tempfile.TemporaryDirectory(prefix="rtlflow-cut-") as tmp:
        work = Path(tmp)
        if plan.get("shell") and only is None:
            sh = plan["shell"]
            segs = [{"raw": clip, "crop": "", "tab": line["tab"], "from": 0, "to": d, "speed": 1, "still": True,
                     "caption": sh["caption"], "note": sh["note"]}
                    for line, (clip, d) in zip(sh["lines"], shell_clips(work, sh["lines"], w, h))] + segs
        total = sum((s["to"] - s["from"]) / s["speed"] for s in segs)
        tabs = list(dict.fromkeys(s["tab"] for s in segs))
        frames = {t: frame(work / f"frame{i}.png", x, y, w, h, t) for i, t in enumerate(tabs)}
        with cf.ThreadPoolExecutor(8) as ex:
            caps = list(ex.map(lambda i: caption(work / f"cap{i}.png", segs[i], x, y + h + 12, w), range(len(segs))))
            auto = plan.get("auto")
            times = sorted({-1.0, *(t for s in auto["steps"] for t in (s["at"], s["done"]) if t is not None)}) if auto else []
            panels = list(ex.map(lambda i: panel(work / f"panel{i}.png", auto["steps"], times[i], y - BAR, h + BAR),
                                 range(len(times))))
        starts, t = [], 0.0
        for s in segs:
            starts.append(t)
            t += (s["to"] - s["from"]) / s["speed"]

        def clip(i: int) -> Path:
            s, f = segs[i], work / f"seg{i:03d}.mp4"
            d = (s["to"] - s["from"]) / s["speed"]
            same = i > 0 and segs[i - 1]["caption"] == s["caption"]
            a, b = (-1.0, -0.5) if s.get("still") else (s["from"], s["to"])
            shown = [k for k, t in enumerate(times) if t < b and (k + 1 == len(times) or times[k + 1] > a)]
            side, last = "", "g"
            for n, k in enumerate(shown):
                begin = max(0.0, (times[k] - a) / s["speed"])
                side += f"[{last}][{n + 3}:v]overlay=format=gbrp:enable='gte(t,{begin:.3f})'[q{n}];"
                last = f"q{n}"
            if auto and auto.get("end"):
                el = "0" if s.get("still") else f"clip({a}+t*{s['speed']}-{auto['start']},0,{auto['end'] - auto['start']:.2f})"
                font = term_font("Bold")
                side += (f"[{last}]drawtext={f'fontfile={font}' if font else 'font=monospace'}:fontsize=52:fontcolor=0x{INK}:"
                         f"x={PANEL[0] + 16}:y={y + h - 150}:text='%{{eif\\:trunc(({el})/60)\\:d\\:2}}\\:"
                         f"%{{eif\\:mod(trunc({el}),60)\\:d\\:2}}'[clk];")
                last = "clk"
            graph = (f"[0:v]{s['crop']}setpts=(PTS-STARTPTS)/{s['speed']},fps={FPS},scale={w}:{h}:flags=lanczos,format=gbrp,"
                     f"pad={W}:{H}:{x}:{y}:0x{PAPER},setsar=1[v];[v][1:v]overlay=format=gbrp[f];"
                     f"[2:v]format=rgba{'' if same else ',fade=in:d=0.3:alpha=1'}[c];[f][c]overlay=format=gbrp[g];{side}"
                     f"color=0x{INK}:s={W}x6:r={FPS},format=gbrp[p];"
                     f"[{last}][p]overlay=x='-{W}+{W}*({starts[i]:.3f}+t)/{total:.3f}':y={H - 6}:format=gbrp:shortest=0,{YUV}[o]")
            loop = ("-loop", "1", "-framerate", str(FPS), "-i")
            ff("-ss", str(s["from"]), "-t", str(s["to"] - s["from"]), "-i", str(s["raw"]), *loop, str(frames[s["tab"]]),
               *loop, str(caps[i]), *(a for k in shown for a in (*loop, str(panels[k]))), "-filter_complex", graph, "-map", "[o]", *ENC, "-t", f"{d:.3f}", str(f))
            return f

        with cf.ThreadPoolExecutor(6) as ex:
            clips = list(ex.map(clip, range(len(segs))))
        if only is None:
            length = {"title": TITLE_S, "flow": FLOW_S, "ppa": PPA_S, "end": END_S}
            c = {k: card_clip(v, length[k], work / f"{k}.mp4") for k, v in cards(work, plan).items()}
            clips = [c[k] for k in ("title", "flow") if k in c] + clips + [c[k] for k in ("ppa", "end") if k in c]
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
        print(f"{n.output}: {out:.0f} s + cards {TITLE_S + FLOW_S + END_S} s")
        return 0
    render(json.loads(n.plan.read_text()), n.output, {int(i) for i in n.only.split(",")} if n.only else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
