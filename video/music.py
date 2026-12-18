"""Original background music for a rendered video, timed to its cut plan.

    .venv/bin/python video/music.py cut.json final.mp4 -o final-music.mp4 [--lufs -20]
    .venv/bin/python video/music.py cut.json final.mp4 -o final-music.mp4 --track song.mp3 [--skip 0]   # someone else's
    ... --track song.mp3 --piece 0:0-205 --piece 200.4:0-93:2:3 ...   # placed by hand: AT:FROM-TO[:FADE_IN[:FADE_OUT]]

Calm while the flow works, more motion once a version passes, another progression while the optimiser searches, a
bell when something good happens (a pass, timing met, a better FOM), and a resolved chord on the end card. Every sound
is synthesised here (FM electric piano, pad, bass, soft drums, bell), so there is nothing to license.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import edit

SR = 44100
BPM = 88
BEAT = 60 / BPM
BAR = 4 * BEAT
rng = np.random.default_rng(7)

# (bass, pad voicing) as MIDI notes, D major
D9, BM7, GMAJ7, A6SUS, FSM7 = ((38, [57, 61, 64, 66]), (35, [57, 59, 62, 66]), (43, [55, 59, 62, 66]),
                               (45, [57, 59, 62, 64]), (42, [54, 57, 61, 64]))
HOME = [D9, BM7, GMAJ7, A6SUS]      # I vi IV V
AWAY = [BM7, GMAJ7, D9, A6SUS]      # vi IV I V: every other 8 bars, so the loop does not wear thin
SEARCH = [GMAJ7, A6SUS, FSM7, BM7]  # IV V iii vi: unresolved, still looking


def hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def tt(seconds: float) -> np.ndarray:
    return np.arange(int(seconds * SR)) / SR


class Mix:
    def __init__(self, seconds: float):
        self.dry = np.zeros((2, int(seconds * SR) + SR * 8))
        self.wet = np.zeros_like(self.dry)  # sent to the reverb

    def add(self, at: float, sig: np.ndarray, gain: float, pan: float = 0.0, send: float = 0.0) -> None:
        i = int(at * SR)
        n = min(len(sig), self.dry.shape[1] - i)
        if n <= 0:
            return
        lr = np.array([np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)])[:, None] * gain
        self.dry[:, i:i + n] += lr * sig[:n]
        if send:
            self.wet[:, i:i + n] += lr * sig[:n] * send


# ---------------------------------------------------------------- instruments

def epiano(f: float, dur: float, vel: float) -> np.ndarray:
    t = tt(dur + 1.6)
    index = vel * (1.8 * np.exp(-t * 7) + 0.35)
    tone = np.sin(2 * np.pi * f * t + index * np.sin(2 * np.pi * f * t)) + 0.12 * np.sin(4 * np.pi * f * t) * np.exp(-t * 9)
    env = (1 - np.exp(-t / 0.003)) * np.exp(-t / 1.3) * np.where(t > dur, np.exp(-(t - dur) / 0.3), 1)
    return tone * env * (1 + 0.08 * np.sin(2 * np.pi * 4.3 * t)) * vel


def pad(notes: list[int], dur: float) -> np.ndarray:
    t = tt(dur + 2.0)
    out = np.zeros_like(t)
    for m in notes:
        for cents in (-5, 4):
            f = hz(m + cents / 100)
            for h in range(1, 8):
                out += np.sin(2 * np.pi * f * h * t + rng.uniform(0, 2 * np.pi)) * (0.8 ** h) / h
    env = np.minimum(1, t / 1.4) * np.where(t > dur, np.exp(-(t - dur) / 0.7), 1)
    return out * env * (1 + 0.05 * np.sin(2 * np.pi * 0.23 * t)) / (len(notes) * 4)


def bass(f: float, dur: float) -> np.ndarray:
    t = tt(dur + 0.3)
    env = (1 - np.exp(-t / 0.01)) * (0.65 + 0.35 * np.exp(-t / 0.25)) * np.where(t > dur, np.exp(-(t - dur) / 0.06), 1)
    return (np.sin(2 * np.pi * f * t) + 0.25 * np.sin(4 * np.pi * f * t) + 0.08 * np.sin(6 * np.pi * f * t)) * env


def kick() -> np.ndarray:
    t = tt(0.45)
    phase = 2 * np.pi * np.cumsum(46 + 70 * np.exp(-t * 32)) / SR
    return np.sin(phase) * np.exp(-t * 8) * (1 - np.exp(-t / 0.002))


def shaker() -> np.ndarray:
    n = rng.standard_normal(int(0.12 * SR))
    n = np.diff(np.diff(n, prepend=0), prepend=0)  # brighter
    t = tt(0.12)
    return n * (1 - np.exp(-t / 0.006)) * np.exp(-t * 40) / 4


def bell(f: float, vel: float = 1.0) -> np.ndarray:
    t = tt(4.5)
    tone = np.sin(2 * np.pi * f * t + 1.6 * np.exp(-t * 1.5) * np.sin(2 * np.pi * 3.5 * f * t))
    return tone * (1 - np.exp(-t / 0.002)) * np.exp(-t / 1.6) * vel


def reverb(x: np.ndarray, seconds: float = 2.8, decay: float = 0.85) -> np.ndarray:
    """Convolution with a dark, decaying noise tail, separately for each channel (overlap-add)."""
    t = tt(seconds)
    out = np.zeros((2, x.shape[1] + len(t)))
    block = 1 << 18
    for ch in range(2):
        ir = rng.standard_normal(len(t)) * np.exp(-t * 6.9 / (seconds * decay))
        ir = np.convolve(ir, np.ones(12) / 12, mode="same")  # darker
        ir /= np.sqrt(np.sum(ir ** 2))
        size = 1 << int(np.ceil(np.log2(block + len(ir))))
        spec = np.fft.rfft(ir, size)
        for i in range(0, x.shape[1], block):
            seg = x[ch, i:i + block]
            y = np.fft.irfft(np.fft.rfft(seg, size) * spec, size)[:len(seg) + len(ir) - 1]
            out[ch, i:i + len(y)] += y
    return out[:, :x.shape[1]]


# ---------------------------------------------------------------- arrangement

def timeline(plan: dict, video: Path) -> dict[str, float]:
    """When things happen in the finished video, in seconds."""
    total = edit.ffprobe(video)["d"]
    segs = plan["segments"]
    run_len = sum((s["to"] - s["from"]) / s["speed"] for s in segs)
    cards_after = (edit.PPA_S if plan.get("ppa") else 0) + edit.END_S
    start = total - cards_after - run_len  # after the title, the flow chart and the shell
    marks: dict[str, float] = {"total": total, "run": start, "cards": total - cards_after, "end": total - edit.END_S}
    at = start
    for s in segs:
        cap = s["caption"]
        if re.match(r"第 \d+ 版通過測試", cap):
            marks.setdefault("pass", at)
        elif "時序達標" in cap and "→" not in cap:
            marks.setdefault("met", at)
        elif cap.startswith("第 1 輪優化"):
            marks.setdefault("opt", at)
        elif re.match(r"第 \d+ 輪：FOM .*→", cap):
            marks.setdefault("better", at)
        at += (s["to"] - s["from"]) / s["speed"]
    return marks


def compose(m: dict[str, float]) -> np.ndarray:
    total = m["total"]
    mix = Mix(total)
    bar_at = lambda t: np.ceil(t / BAR - 0.25) * BAR  # noqa: E731  the bar a change of section starts on

    # Sections: (start, progression, layers, energy)
    sections = [(0.0, HOME, {"pad", "bell"}, 0.5), (bar_at(m["run"]), HOME, {"pad", "ep", "bass"}, 0.65)]
    if "pass" in m:
        sections.append((bar_at(m["pass"]), HOME, {"pad", "ep", "bass", "kick", "shaker"}, 0.85))
    if "opt" in m:
        sections.append((bar_at(m["opt"]), SEARCH, {"pad", "ep", "bass", "kick", "shaker", "busy"}, 0.85))
    if "better" in m:
        sections.append((bar_at(m["better"]), HOME, {"pad", "ep", "bass", "kick", "shaker", "air", "melody"}, 1.0))
    sections.append((bar_at(m["cards"]), HOME, {"pad", "ep", "bass", "air", "melody"}, 0.9))
    end_bar = bar_at(m["end"])
    sections = [s for s in sections if s[0] < end_bar]

    k = kick()
    for i, (s0, prog, layers, energy) in enumerate(sections):
        s1 = sections[i + 1][0] if i + 1 < len(sections) else end_bar
        n_bars = int(round((s1 - s0) / BAR))
        for b in range(n_bars):
            t0 = s0 + b * BAR
            phrase = AWAY if prog is HOME and (b // 8) % 2 else prog
            root, voicing = phrase[b % len(phrase)]
            breath = b % 16 == 15  # a bar with only the pad and bass
            mix.add(t0, pad(voicing, BAR), 0.55, send=0.5)
            if "air" in layers:
                mix.add(t0, pad([n + 12 for n in voicing[1:]], BAR), 0.22, pan=0.2, send=0.6)
            if "bass" in layers:
                mix.add(t0, bass(hz(root), BEAT * 2.4), 0.16)
                mix.add(t0 + BEAT * 2.5, bass(hz(root), BEAT * 1.3), 0.11)
            if "ep" in layers and not breath:
                tones = sorted(voicing) + [voicing[0] + 12]
                order = [0, 2, 1, 3, 4, 2, 3, 1] if b % 2 == 0 else [0, 3, 2, 4, 1, 3, 2, 4]
                step = BEAT / 2
                for j, o in enumerate(order):
                    swing = 0.035 if j % 2 else 0.0
                    vel = (0.55 if j % 2 else 0.75) * rng.uniform(0.85, 1.0)
                    mix.add(t0 + j * step + swing, epiano(hz(tones[o] + 12), step * 1.6, vel), 0.2 * energy,
                            pan=-0.35 + 0.1 * (o % 3), send=0.35)
                    if "busy" in layers and j % 2 == 1:  # a quieter echo between the eighths
                        mix.add(t0 + j * step + step / 2, epiano(hz(tones[(o + 2) % 5] + 24), step, 0.4), 0.06,
                                pan=0.45, send=0.5)
            if "kick" in layers and not breath:
                for beat, g in ((0, 0.22), (2, 0.14)):
                    mix.add(t0 + beat * BEAT, k, g * energy)
            if "shaker" in layers and not breath:
                for j in range(8):
                    mix.add(t0 + j * BEAT / 2 + (0.035 if j % 2 else 0), shaker(), (0.06 if j % 2 else 0.035) * energy,
                            pan=0.4)
            if "bell" in layers and b % 2 == 0:
                for j, n in enumerate((voicing[-1] + 12, voicing[-2] + 12)):
                    mix.add(t0 + j * BEAT * 2, bell(hz(n), 0.6), 0.07, pan=0.3, send=0.8)
            if "melody" in layers:
                line = [voicing[-1] + 12, voicing[-2] + 12, voicing[-3] + 12, voicing[-2] + 12]
                for j, n in enumerate(line):
                    mix.add(t0 + j * BEAT, bell(hz(n), 0.55 if j else 0.75), 0.06, pan=0.25, send=0.7)

    # The ending: the home chord, held, and a last bell.
    root, voicing = D9
    mix.add(end_bar, pad(voicing, total - end_bar), 0.6, send=0.6)
    mix.add(end_bar, pad([n + 12 for n in voicing[1:]], total - end_bar), 0.25, send=0.6)
    mix.add(end_bar, bass(hz(root), 3.0), 0.3)
    for j, n in enumerate((62, 66, 69, 74)):
        mix.add(end_bar + j * 0.12, epiano(hz(n + 12), 3.0, 0.6), 0.12, send=0.5)
    mix.add(end_bar + 0.6, bell(hz(81), 0.7), 0.08, send=0.9)

    # Accents where the flow does something good.
    for key in ("pass", "met", "better"):
        if key in m:
            for j, n in enumerate((74, 78, 81, 86)):
                mix.add(m[key] + j * 0.09, bell(hz(n), 0.8 - 0.1 * j), 0.07, pan=-0.3 + 0.2 * j, send=0.9)

    out = mix.dry + 0.32 * reverb(mix.wet)
    n = int(total * SR)
    out = out[:, :n]
    t = tt(total)[:n]
    out *= np.minimum(1, t / 2.5) * np.minimum(1, (total - t) / 4.0)  # fade in and out
    return out / np.max(np.abs(out)) * 0.9


def flatten(src: Path, dst: Path, share: float) -> None:
    """Narrow the gap between quiet and loud passages without changing their order: a slow gain from the short-term
    loudness (EBU R128, 3 s windows), so nothing pumps on the beat."""
    import wave
    log = subprocess.run(["ffmpeg", "-hide_banner", "-v", "verbose", "-i", str(src), "-af", "ebur128", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    t, s = np.array([(float(a), float(b)) for a, b in re.findall(r"t: *([0-9.]+) .*?S: *(-?[0-9.]+)", log)]).T
    t = t - 1.5  # the middle of the window each value describes
    s = np.maximum(s, np.percentile(s, 5))  # silence at the very start and end is not a passage to raise
    gain_db = share * np.clip(np.percentile(s, 95) - s, 0, 24)
    gain_db = np.convolve(np.pad(gain_db, 20, mode="edge"), np.ones(41) / 41, mode="valid")  # 4 s smoothing
    with wave.open(str(src), "rb") as w:
        rate, n = w.getframerate(), w.getnframes()
        x = np.frombuffer(w.readframes(n), "<i2").reshape(-1, 2).astype(np.float64) / 32768
    g = 10 ** (np.interp(np.arange(n) / rate, t, gain_db) / 20)
    x *= g[:, None]
    write_wav(dst, (x / max(1.0, np.max(np.abs(x)) / 0.98)).T)


def write_wav(path: Path, x: np.ndarray) -> None:
    import wave
    pcm = (np.clip(x.T, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def fit_track(track: Path, skip: float, total: float, wav: Path, xfade: float = 4.0) -> None:
    """The recording from `skip`, repeated with crossfades until it covers `total`, faded in and out."""
    length = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(track)],
                                  capture_output=True, text=True, check=True).stdout) - skip
    copies = max(1, int(np.ceil((total - xfade) / (length - xfade))))
    graph = "".join(f"[0:a]atrim=start={skip},asetpts=PTS-STARTPTS,aformat=sample_rates={SR}:channel_layouts=stereo[c{i}];"
                    for i in range(copies))
    joined = "[c0]"
    for i in range(1, copies):
        graph += f"{joined}[c{i}]acrossfade=d={xfade}[x{i}];"
        joined = f"[x{i}]"
    graph += f"{joined}atrim=end={total},afade=t=in:d=1.5,afade=t=out:st={total - 5}:d=5[out]"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(track), "-filter_complex", graph, "-map", "[out]",
                    "-c:a", "pcm_s16le", str(wav)], check=True)


def place_pieces(track: Path, pieces: list[str], total: float, wav: Path) -> None:
    """Parts of the recording put where the video needs them, e.g. a drop where the result appears."""
    graph, labels = "", []
    for i, spec in enumerate(pieces):
        at, span, *fades = spec.split(":")
        start, end = (float(v) for v in span.split("-"))
        fin, fout = (float(v) for v in (fades + ["0.05", "0.05"])[:2])
        ms = round(float(at) * 1000)
        graph += (f"[0:a]atrim=start={start}:end={end},asetpts=PTS-STARTPTS,aformat=sample_rates={SR}:channel_layouts=stereo,"
                  f"afade=t=in:d={fin},afade=t=out:st={end - start - fout}:d={fout},adelay={ms}|{ms}[p{i}];")
        labels.append(f"[p{i}]")
    graph += (f"{''.join(labels)}amix=inputs={len(labels)}:normalize=0:duration=longest,"
              f"atrim=end={total},afade=t=out:st={total - 6}:d=6[out]")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(track), "-filter_complex", graph, "-map", "[out]",
                    "-c:a", "pcm_s16le", str(wav)], check=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("plan", type=Path)
    p.add_argument("video", type=Path)
    p.add_argument("-o", "--output", type=Path, required=True)
    p.add_argument("--lufs", type=float, default=-20, help="loudness of the music")
    p.add_argument("--wav", type=Path, help="also keep the music here")
    p.add_argument("--flat", type=float, default=0, metavar="SHARE",
                   help="raise quiet passages by this share of their distance to the loudest ones (0.6: 17 dB -> 7 dB)")
    p.add_argument("--track", type=Path, help="use this recording instead of composing; repeated with a crossfade if short")
    p.add_argument("--skip", type=float, default=0, help="with --track: seconds to skip at its start")
    p.add_argument("--piece", action="append", default=[], metavar="AT:FROM-TO[:IN[:OUT]]",
                   help="with --track: play FROM-TO of it at video second AT, with fades; overlapping pieces mix")
    a = p.parse_args()
    m = timeline(json.loads(a.plan.read_text()), a.video)
    print({k: round(v, 1) for k, v in m.items()})
    with tempfile.TemporaryDirectory() as tmp:
        wav = a.wav or Path(tmp) / "music.wav"
        if a.track and a.piece:
            place_pieces(a.track, a.piece, m["total"], wav)
        elif a.track:
            fit_track(a.track, a.skip, m["total"], wav)
        else:
            write_wav(wav, compose(m))
        if a.flat:
            even = Path(tmp) / "flat.wav"
            flatten(wav, even, a.flat)
            wav = even
        probe = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(wav), "-af", f"loudnorm=I={a.lufs}:TP=-1.5:print_format=json",
                                "-f", "null", "-"], capture_output=True, text=True).stderr
        j = json.loads(probe[probe.rindex("{"):probe.rindex("}") + 1])  # the report, without what ffmpeg prints after it
        norm = (f"loudnorm=I={a.lufs}:TP=-1.5:linear=true:measured_I={j['input_i']}:measured_TP={j['input_tp']}:"
                f"measured_LRA={j['input_lra']}:measured_thresh={j['input_thresh']}")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(a.video), "-i", str(wav), "-filter_complex",
                        f"[1:a]{norm},aresample=48000[a]", "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac",
                        "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(a.output)], check=True)
    print(a.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
