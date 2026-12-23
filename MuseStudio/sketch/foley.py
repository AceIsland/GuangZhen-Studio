"""Synthesize dry mono cues in memory, without downloading sound libraries."""

import numpy as np
from scipy.signal import butter, sosfilt

SR = 48000


def timeline(seconds):
    return np.arange(round(SR * seconds), dtype=np.float64) / SR


def grain(rng, t, lo, hi):
    x = rng.standard_normal(t.size)
    bp = butter(2, [lo, hi], btype="bandpass", fs=SR, output="sos")
    x = sosfilt(bp, x)
    return x / (np.sqrt(np.mean(x**2)) + 1e-12)


def add(buffer, start, wave):
    first = round(SR * start)
    last = min(len(buffer), first + len(wave))
    if last > first:
        buffer[first:last] += wave[: last - first]


def partials(t, modes):
    return sum(a * np.exp(-t / decay) * np.sin(2 * np.pi * hz * t) for hz, a, decay in modes)


def porcelain(t, scale, damping):
    # Thin ceramic has unevenly spaced, paired bending modes.
    modes = [
        (838, 1.0, 0.085),
        (843, 0.40, 0.074),
        (1542, 0.74, 0.064),
        (2388, 0.46, 0.045),
        (3452, 0.30, 0.041),
        (5193, 0.19, 0.022),
        (7320, 0.09, 0.013),
    ]
    return partials(t, [(f * scale, a, decay * damping) for f, a, decay in modes])


def bowl(rng):
    y = np.zeros_like(timeline(0.54))
    t = timeline(0.46)
    for delay, gain, ratio in [(0.009, 1.0, 1.0), (0.081, 0.28, 1.013)]:
        body = partials(t, [(347, 0.64, 0.014), (671, 0.38, 0.012), (1825, 0.31, 0.021)])
        click = 0.64 * grain(rng, t, 1240, 8900) * np.exp(-t / 0.00165)
        rim = porcelain(t, ratio, 1.0) + 0.44 * porcelain(t, 1.113, 0.64)
        add(y, delay, gain * (body + click + rim) * (1 - np.exp(-t / 0.00017)))
    return y


def kibble(rng):
    # Two small rolls of dry pellets, followed by a few individual taps.
    time = timeline(0.86)
    y = np.zeros_like(time)
    t = timeline(0.083)
    for center, width, count, gain in [
        (0.128, 0.058, 32, 0.83),
        (0.377, 0.071, 41, 1.0),
        (0.56, 0.052, 12, 0.59),
        (0.689, 0.031, 4, 0.42),
    ]:
        y += 0.037 * gain * np.exp(-0.5 * ((time - center) / width) ** 2) * grain(rng, time, 850, 6550)
        for when in rng.normal(center, width, count):
            if when < 0.012:
                continue
            pitch = rng.uniform(790, 2030)
            body = partials(t, [(pitch, 0.53, 0.0028), (pitch * 2.1, 0.29, 0.0017)])
            chip = grain(rng, t, 1180, rng.uniform(4660, 9500)) * np.exp(-t / rng.uniform(0.0009, 0.0032))
            rim = rng.uniform(0.02, 0.16) * porcelain(t, 1.0, 0.18)
            tap = (0.40 * chip + body + 1.12 * rim) * (1 - np.exp(-t / 0.00014))
            add(y, when, gain * rng.uniform(0.21, 0.72) * tap)
    return y


def slide(rng):
    t = timeline(1.01)
    # Uneven pressure, then a much smaller final nudge.
    progress = np.clip((t - 0.03) / 0.671, 0, 1)
    speed = np.sin(np.pi * progress) ** 0.82 * (1 - 0.84 * np.exp(-(((t - 0.32) / 0.068) ** 2)))
    speed += 0.48 * np.exp(-(((t - 0.786) / 0.049) ** 2))
    pressure = np.exp(0.25 * grain(rng, t, 6, 24) + 0.14 * grain(rng, t, 32, 91))
    floor = (
        0.052 * grain(rng, t, 99, 288)
        + 0.096 * grain(rng, t, 346, 584)
        + 0.082 * grain(rng, t, 787, 1005)
        + 0.093 * grain(rng, t, 1430, 3230)
        + 0.028 * grain(rng, t, 3130, 6800)
    )
    y = floor * pressure * speed
    # The foot ring skips over the wood grain, exciting the same bowl.
    u = timeline(0.043)
    contact = partials(u, [(176, 0.33, 0.0063), (426, 0.53, 0.0038), (691, 0.19, 0.002)])
    ring = porcelain(u, 0.997, 0.056)
    when = 0.03
    while when < 0.861:
        index = round(when * SR)
        v = speed[index]
        impulse = contact + ring * rng.uniform(0.22, 0.59)
        add(y, when, v**0.5 * pressure[index] * rng.uniform(0.16, 0.53) * impulse)
        when += rng.uniform(0.001, 0.0047) / (0.13 + v)
    for delay, amplitude in [(0.022, 0.55), (0.701, 0.26), (0.851, 0.38)]:
        add(y, delay, amplitude * (contact + 0.43 * porcelain(u, 1.0, 0.138)))
    return y


def pluck(rng, hz, seconds, decay, bend=0.0, color=1.0):
    t = timeline(seconds)
    # The initial stretch relaxes, then a finger lightly slides up the string.
    lift = 0.5 + 0.5 * np.tanh((t - 0.17) / 0.047)
    f = hz * (1 + 0.009 * np.exp(-t / 0.019)) * 2 ** (bend * lift / 12)
    phase = 2 * np.pi * np.cumsum(f) / SR
    string = np.zeros_like(t)
    for j in range(1, 18):
        amp = np.sin(0.212 * np.pi * j) * np.exp(-0.085 * j / color) / j**1.16
        harmonic = np.sin(phase * j * np.sqrt(1 + 0.00006 * j**2))
        string += amp * harmonic * np.exp(-t * (1 + 0.097 * j**1.52) / decay)
    box = partials(t, [(173, 0.06, 0.029), (316, 0.086, 0.039), (542, 0.052, 0.027)])
    finger = (0.063 * grain(rng, t, 442, 2300) + 0.018 * grain(rng, t, 2120, 6840)) * np.exp(-t / 0.006)
    return (string + box + finger) * (1 - np.exp(-t / 0.0012))


def dong(rng):
    y = np.zeros_like(timeline(0.89))
    add(y, 0.01, pluck(rng, 155.56, 0.88, 0.183, bend=3.6, color=1.23))
    return y


def tag(rng):
    y = np.zeros_like(timeline(0.85))
    for start, hz, level, length in [
        (0.009, 392.0, 0.75, 0.052),
        (0.122, 329.63, 0.57, 0.053),
        (0.263, 523.25, 0.82, 0.124),
        (0.264, 261.63, 0.62, 0.101),
    ]:
        add(y, start, level * pluck(rng, hz, 0.85 - start, length, color=0.76))
    return y


def render(cue, seed):
    rng = np.random.default_rng(seed)
    dry = cue(rng)
    y = dry.copy()
    # A few low-level early reflections keep the point sources near and dry.
    for lag, gain in [(0.0037, 0.089), (0.0072, -0.044), (0.0112, 0.029), (0.0198, 0.018)]:
        add(y, lag, gain * dry)
    y = sosfilt(butter(2, [62, 13300], btype="bandpass", fs=SR, output="sos"), y)
    y[:384] *= np.sin(np.linspace(0, np.pi / 2, 384)) ** 2
    y[-1920:] *= np.cos(np.linspace(0, np.pi / 2, 1920)) ** 2
    y *= 10 ** (-5 / 20) / np.max(np.abs(y))
    return y


def swish(rng):
    t = timeline(0.52)
    return grain(rng, t, 180, 3800) * np.sin(np.pi * t / 0.52) ** 3 * np.exp(-t / 0.42)


def bell(rng):
    y = np.zeros_like(timeline(0.89))
    for time, pitch in [(0.01, 830), (0.22, 660)]:
        t = timeline(0.65)
        add(
            y,
            time,
            partials(t, [(pitch, 1.0, 0.16), (pitch * 2.02, 0.32, 0.08)]) * (1 - np.exp(-t / 0.002)),
        )
    return y


def knock(rng):
    y = np.zeros_like(timeline(0.48))
    t = timeline(0.17)
    for time in [0.01, 0.21]:
        add(
            y,
            time,
            partials(t, [(167, 1.0, 0.035), (467, 0.41, 0.013)])
            + 0.38 * grain(rng, t, 345, 2580) * np.exp(-t / 0.004),
        )
    return y


CUES = {fn.__name__: fn for fn in (bowl, kibble, slide, dong, tag, swish, bell, knock)}
