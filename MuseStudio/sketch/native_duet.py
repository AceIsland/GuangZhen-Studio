"""Adjust timing of intact H3 performances in the two-seat cafe template."""

import json

import av
import cv2
import numpy as np
from scipy import ndimage
import soundfile as sf

if __package__:
    from . import roster
else:
    import roster

FPS = 24
RATE = 48000


def speech_frames(wave, frames):
    """Use each isolated track, leaving short consonants and breaths inside the line."""
    samples, sr = sf.read(wave)
    if sr != RATE or samples.shape != (frames * (RATE // FPS),) or not np.isfinite(samples).all():
        raise ValueError("双人对白与镜头长度不一致。")
    rms = np.sqrt(np.mean(samples.reshape(frames, -1) ** 2, axis=1))
    active = rms > max(0.004, rms.max() * 0.038)
    # Keep leading and trailing speech when merging nearby activity.
    ids = np.flatnonzero(active)
    if len(ids):
        for group in np.split(ids, np.flatnonzero(np.diff(ids) > 12) + 1):
            active[group[0] : group[-1] + 1] = True
    return active


def entries(active, opening):
    """Find a visible opening after rest near an actual voice attack, in frame units."""
    n = len(opening)
    result = []
    for start in np.flatnonzero(active & ~np.r_[False, active[:-1]]):
        if start < 4 or start >= n - 2:
            continue
        # A sustained smile or a stunned, open mouth is not another speech onset.
        lo, hi = max(1, start - 14), min(n - 2, start + 7)
        options = []
        for i in range(lo, hi + 1):
            pre = opening[max(0, i - 5) : i]
            post = opening[i : min(n, i + 6)]
            if len(pre) < 2 or np.median(pre) > 0.089 or np.median(post) < 0.11:
                continue
            if not (opening[i - 1] < 0.097 <= opening[i]) or np.max(post) - np.median(pre) < 0.061:
                continue
            if i < start and active[i:start].any():
                continue
            options.append(i)
        if not options:
            continue
        found = min(options, key=lambda i: abs(i - (start - 2)))
        delta = start - 2 - found
        if abs(delta) <= 2:
            continue
        delta = int(np.clip(delta, -6, 8))
        result.append((int(found), delta))
    return result


def target_times(active, opening):
    """Continuous output-to-source map, anchored to the first and last frame of this take."""
    n = len(opening)
    t = np.arange(n)
    mouth = ndimage.gaussian_filter1d(opening.astype(float), 0.62, mode="nearest")
    shifts = np.zeros(n)
    for reverse in (False, True):
        points = entries(active[::-1], mouth[::-1]) if reverse else entries(active, mouth)
        for frame, delta in points:
            if reverse:
                # A closure before the end may simply be a bilabial consonant.
                if delta < 0:
                    continue
                frame, delta = n - 1 - frame, -min(delta, 3)
            center = frame + delta
            if not 0 < center < n - 1:
                continue
            # Slow down through quiet frames and return to real time after the consonant.
            left = max(0, center - max(9, delta * 3, abs(delta) + 2))
            right = min(n - 1, center + max(9, -delta * 3, abs(delta) + 2))
            ramp = np.interp(t, [left, center, right], [0, delta, 0])
            shifts = np.where(abs(ramp) > abs(shifts), ramp, shifts)
    return t - shifts


def sequence(target, motion):
    """Closest monotone integer edit. Retain natural frames, never interpolate a face."""
    n = len(target)
    if np.array_equal(target, np.arange(n)):
        return np.arange(n)
    # State = (camera frame, previous step). No reverse motion or extended freezes.
    states = {(0, 1): (0.0, [0])}
    for t in range(1, n):
        new = {}
        for (pos, prev), (cost, path) in states.items():
            for step in (1, 0, 2):
                x = pos + step
                if x >= n or (step == prev == 0) or n - 1 - x > 2 * (n - 1 - t):
                    continue
                error = abs(x - target[t])
                if error > 1.6 and x != t:
                    continue
                extra = 0.0
                if step != 1:
                    extra = (
                        0.23 + min(12.0, float(np.mean(motion[pos : x + 2]))) * 0.32 + 1.1 * (prev == step)
                    )
                score = cost + error**2 * 1.8 + extra
                if (x, step) not in new or score < new[x, step][0]:
                    new[x, step] = score, path + [x]
        states = new
    return np.asarray(min(states.values())[1], dtype=int)


def motion_cost(planes, boxes):
    height, width = planes[0].shape[0] * 2 // 3, planes[0].shape[1]
    x, y = np.maximum(0, np.floor(boxes[:, :2].min(0)).astype(int))
    right, bottom = np.minimum((width, height), np.ceil(boxes[:, 2:4].max(0)).astype(int))
    if right <= x or bottom <= y:
        raise ValueError("人物位置超出画面。")
    views = [cv2.GaussianBlur(frame[y:bottom, x:right], (5, 5), 1)[::2, ::2] for frame in planes]
    diff = [np.mean(cv2.absdiff(a, b)) for a, b in zip(views, views[1:])]
    return np.r_[diff[0], diff, diff[-1]]


def guard_band(boxes, tracks, width):
    """Restrict the blend to columns separating the two faces across both source times."""
    indices = np.concatenate(tracks)
    left = int(np.ceil(boxes[indices, 0, 2].max())) + 10
    right = int(np.floor(boxes[indices, 1, 0].min())) - 10
    if right - left < 16 or left < 0 or right >= width:
        return None
    middle = (left + right) // 2
    radius = min(30, (right - left) // 2)
    return (middle - radius + 1) // 2 * 2, (middle + radius) // 2 * 2


def combine(first, second, band):
    if first is second:
        return first
    result = first.copy()
    h, w = first.shape[0] * 2 // 3, first.shape[1]
    for start, end, scale in ((0, h, 1), (h, h + h // 4, 2), (h + h // 4, h + h // 2, 2)):
        a, b = [point // scale for point in band]
        dest = result[start:end].reshape(-1, w // scale)
        src = second[start:end].reshape(-1, w // scale)
        u = np.linspace(0, 1, b - a, dtype="float32")[None, :]
        alpha = u * u * (3 - 2 * u)
        dest[:, b:] = src[:, b:]
        dest[:, a:b] = np.rint(dest[:, a:b] * (1 - alpha) + src[:, a:b] * alpha)
    return result


def timing(planes, boxes, active, opening, hold=None):
    n = len(planes)
    if boxes.shape != (n, 2, 4) or active.shape != (n, 2) or opening.shape != (n, 2):
        raise ValueError("双人的画面和声轨长度不一致。")
    # End both edits on the actual reaction frame, never skip ahead to get to the freeze.
    last = n - 1
    if hold is not None and 0 < hold < n:
        end_of_speech = int(np.flatnonzero(active.any(axis=1)).max(initial=-1)) + 1
        last = min(last, max(hold, end_of_speech))
    tracks = []
    for role in range(2):
        target = target_times(active[:, role], opening[:, role])
        motion = motion_cost(planes, boxes[:, role])
        path = sequence(target[: last + 1], motion)
        tracks.append(np.pad(path, (0, n - len(path)), mode="edge"))
    band = guard_band(boxes, tracks, planes[0].shape[1])
    if band is None:
        # Crossing the face boundary is worse than leaving a small timing error alone.
        tracks = [np.minimum(np.arange(n), last) for _ in range(2)]
    return tracks, band


def hold_frame(work, key, script, n):
    if not script.get("freeze") or key != max(script["shot_directions"]):
        return None
    times = json.loads((work / "timing.json").read_text("utf8"))
    freeze = max(script["freeze"], times[-1][1])
    return n - round((script["duration"] - freeze) * FPS)


def write_video(dest, planes, tracks, band):
    temp = dest.with_suffix(".part.mp4")
    with av.open(str(temp), "w") as output:
        stream = output.add_stream("libx264", rate=FPS)
        stream.width = planes[0].shape[1]
        stream.height = planes[0].shape[0] * 2 // 3
        stream.pix_fmt = "yuv420p"
        # Keep the camera pixels exactly intact until final captioning and export.
        stream.options = {"crf": "0", "preset": "veryfast", "threads": "4"}
        for i, (a, b) in enumerate(zip(*tracks, strict=True)):
            src = combine(planes[a], planes[b], band)
            frame = av.VideoFrame.from_ndarray(src, format="yuv420p")
            frame.pts = i
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode(None):
            output.mux(packet)
    temp.replace(dest)


def process(work, key, script, tracking):
    dest = work / "lips"
    dest.mkdir(exist_ok=True)
    with av.open(str(work / (key + ".mp4"))) as video:
        planes = [f.to_ndarray(format="yuv420p") for f in video.decode(video=0)]
    n = len(planes)
    if not n or n % FPS:
        raise ValueError("同框镜头时长不符。")
    raw = [cv2.cvtColor(img, cv2.COLOR_YUV2BGR_I420) for img in planes]
    boxes = tracking.locate(raw, 2)
    opened = []
    for j in range(2):
        position, opening, width = tracking.follow(raw, boxes[:, j])
        if not np.isfinite(position).all() or not np.isfinite(opening).all() or position[:, 2:4].min() < 24:
            raise tracking.TrackingError("Unstable face track")
        opened.append(opening)
    del raw
    active = np.column_stack([speech_frames(work / f"{key}-{role}.wav", n) for role in "AB"])
    opening = np.column_stack(opened)
    for j in range(2):
        speaking = active[:, j]
        # Force a re-take only for a clearly missing performance, not a listening smile.
        if speaking.sum() >= FPS and np.percentile(opening[speaking, j], 95) < 0.074:
            raise tracking.TrackingError(f"No visible speech from {'AB'[j]}")
    tracks, band = timing(planes, boxes, active, opening, hold_frame(work, key, script, n))
    info = dict(
        version=roster.NATIVE_VERSION,
        band=band,
        frames=n,
        tracks={r: m.tolist() for r, m in zip("AB", tracks, strict=True)},
    )
    mapping = dest / (key + ".native.json")
    mapping.unlink(missing_ok=True)
    write_video(dest / (key + ".mp4"), planes, tracks, band)
    tmp = mapping.with_suffix(".part")
    tmp.write_text(json.dumps(info), "utf8")
    tmp.replace(mapping)
    print("natural", key, "adjusted frames", [(t != np.arange(n)).sum().item() for t in tracks], flush=True)
