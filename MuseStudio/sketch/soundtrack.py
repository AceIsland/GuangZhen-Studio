"""Stereo score, a full-length dialogue track, room reflections and a story-specific effect."""

import numpy as np
import soundfile as sf
from scipy import signal

from . import foley
from .voice import check_performance, norm, SR
from . import layout


def mix(work, script):
    sr = SR
    total = script["duration"]
    N = sr * total
    rng = np.random.default_rng(script["seed"])
    out = np.zeros((N, 2))

    def play(t, x, level=0, pan=0):
        start = round(t * sr)
        count = min(N - start, len(x))
        gain = np.sqrt([1 - pan, 1 + pan]) * 10 ** (level / 20)
        out[start : start + count] += x[:count, None] * gain

    def fx(t, name, db, pan=0):
        x = foley.render(foley.CUES[name], int(rng.integers(100000)))
        play(t, x / np.max(np.abs(x)), db, pan)

    def pluck(time, midi, loud, pan=0, decay=0.18):
        f = 440 * 2 ** ((midi - 69) / 12)
        t = np.arange(round(sr * 1.08)) / sr
        attack = 1 - np.exp(-t / 0.002)
        phase = 2 * np.pi * f * (t + 0.0001 * (1 - np.exp(-t / 0.02)))
        y = sum(
            k * np.exp(-t * i**0.72 / decay) * np.sin(phase * i * (1 + i * 0.00035))
            for i, k in enumerate([0, 1, 0.43, 0.21, 0.11, 0.055])
            if i
        )
        y *= attack * np.minimum(1, (t[-1] - t) / 0.04)
        play(time, y / np.abs(y).max(), loud, pan)

    for c in range(2):
        air = signal.sosfilt(
            signal.butter(2, [110, 2700], btype="bandpass", fs=sr, output="sos"), rng.normal(size=N)
        )
        out[:, c] += air / air.std() * 0.0013
    speech = norm(check_performance(work, total), -17)
    play(0, speech)
    for c in range(2):
        t = np.arange(int(sr * 0.45)) / sr
        ir = np.exp(-t / 0.069) * rng.normal(size=len(t))
        ir[t < 0.021] = 0
        ir /= np.linalg.norm(ir)
        for tau, amp in [(0.025, 0.58), (0.038, -0.36), (0.061, 0.27)]:
            ir[int(sr * tau) + c * 43] += amp
        echo = signal.fftconvolve(speech, ir)[: len(speech) + len(ir) - 1]
        echo = signal.sosfilt(signal.butter(2, [125, 5700], fs=sr, btype="bandpass", output="sos"), echo)
        out[:, c] += 0.044 * echo[:N]
    # Tie accents to the cut points. Dialogue stays above music and foley.
    takes = layout.shots(total)
    reaction, ending = takes[-2].start, takes[-1].start
    for t, note, vol in [(0.03, 45, -25), (0.16, 57, -27), (0.27, 64, -30)]:
        pluck(t, note, vol, 0.1)
    notes = [52, 59, 62, 66, 64, 50, 57, 52]
    for i, t in enumerate(np.arange(1.0, total - 0.6, 0.72)):
        pluck(t, notes[i % len(notes)], -35, -0.14 if i % 2 else 0.12)
    for cut in takes[1:-2]:
        pluck(cut.start, 59, -28, 0.1)
    fx(reaction + 0.03, "dong", -19, 0.08)
    cue = script["effect"]
    fx(reaction + min(0.83, takes[-2].seconds * 0.31), cue, -20, 0.15)
    if cue == "slide":
        fx(reaction + 1.53, "knock", -24, 0.21)
    pluck(ending - 0.24, 69, -23, 0.1, 0.082)
    pluck(ending - 0.10, 76, -24, 0.1, 0.11)
    fx(ending + 0.08, "tag", -21, -0.04)
    pluck(total - 0.54, 52, -24, 0.10, 0.12)
    pluck(total - 0.36, 45, -21, -0.12, 0.12)
    out[:480] *= np.linspace(0, 1, 480)[:, None]
    out[-4200:] *= np.linspace(1, 0, 4200)[:, None]
    out = norm(out, -16.5)
    a = np.abs(out)
    out = np.where(a > 0.68, np.sign(out) * (0.68 + 0.195 * np.tanh((a - 0.68) / 0.195)), out)
    sf.write(work / "master.wav", out, sr, subtype="PCM_24")
