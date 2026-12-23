"""Second pass. Use the isolated voice, leaving eyes, skin, camera and body motion intact."""

import json
import os
from pathlib import Path
import sys
import time
from functools import lru_cache

if __package__:
    from . import lip_detail, roster
else:
    import lip_detail
    import roster

os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import av
import cv2
import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy import signal, ndimage
from insightface.model_zoo.retinaface import RetinaFace
from insightface.model_zoo.landmark import Landmark
from insightface.app.common import Face

# Isolate model memory from the web server and the H3 renderer.
cv2.setNumThreads(1)


class TrackingError(ValueError):
    pass


def cpu(path, t=3):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = t
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


base = Path(os.getenv("GZ_COMFY_PROFILE", Path.home() / "Documents/ComfyUI")) / "models/insightface/models/buffalo_l"
det = RetinaFace(str(base / "det_10g.onnx"), cpu(base / "det_10g.onnx"))
det.prepare(0, input_size=(640, 640), det_thresh=0.43)
marks = Landmark(str(base / "1k3d68.onnx"), cpu(base / "1k3d68.onnx"))


@lru_cache(maxsize=1)
def load_mouth_model():
    return cpu(Path(__file__).resolve().parents[1] / ".runtime/wav2lip_gan_96.onnx", 5)


def mels(wave):
    x, rate = sf.read(wave)
    if x.ndim == 2:
        x = x.mean(axis=1)
    x = signal.resample_poly(x, 16000, rate)
    if len(x) % 16000:
        raise ValueError("Invalid guide duration")
    frames = len(x) * 24 // 16000
    x = signal.lfilter([1, -0.97], [1], x)
    padded = np.pad(np.pad(x, (0, 4800)), (400, 400), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 800)[::200]
    amp = np.abs(np.fft.rfft(windows * signal.windows.hann(800, sym=False), axis=1))
    # Slaney mel triangles, area normalized. 55 to 7600 Hz, 80 channels.
    step = np.log(6.4) / 27
    edges = np.linspace(55 * 0.015, 15 + np.log(7.6) / step, 82)
    hz = np.where(edges < 15, edges / 0.015, 1000 * np.exp(step * (edges - 15)))
    low, mid, high = hz[:-2, None], hz[1:-1, None], hz[2:, None]
    freq = np.arange(401)[None, :] * 20
    tri = np.maximum(0, np.minimum((freq - low) / (mid - low), (high - freq) / (high - mid)))
    mag = (tri * 2 / (high - low)) @ amp.T
    mel = np.clip(1.6 * np.log10(np.maximum(mag, 1e-5)) + 2.4, -4, 4).astype(np.float32)
    beg = [int(i * 80 / 24) for i in range(frames)]
    return np.stack([mel[:, a : a + 16] for a in beg])[:, None]


def follow(raw, boxes):
    centers = []
    openness = []
    widths = []
    for i, img in enumerate(raw):
        bbox = boxes[i]
        p = marks.get(img, Face(bbox=bbox))[:, :2]
        a, b = p[36:42].mean(0), p[42:48].mean(0)
        roll = np.arctan2(*(b - a)[::-1])
        ax = np.array([np.cos(roll), np.sin(roll)])
        ay = np.array([-ax[1], ax[0]])
        ctr = (a + b) * 0.5
        face = (p - ctr) @ np.stack((ax, ay), 1)
        x, y = face[:17, 0], face[:, 1]
        w = (x.max() - x.min()) * 1.035
        height = y[:17].max() - y[17:27].min()
        upper = y[17:27].min() - height * 0.25
        lower = y[:17].max() + height * 0.065
        cx = (x.max() + x.min()) / 2
        center = ctr + ax * cx + ay * (upper + lower) / 2
        mouth = 0.5 * (p[48] + p[54])
        centers.append([*center, w, lower - upper, roll, *mouth])
        height = np.linalg.norm(p[[61, 62, 63]] - p[[67, 66, 65]], axis=1).mean()
        lip_width = np.linalg.norm(p[48] - p[54])
        openness.append(height / max(1, lip_width))
        widths.append(96 * lip_width / max(w, 1))
    g = np.array(centers)
    g[:, 2:5] = ndimage.gaussian_filter1d(g[:, 2:5], 1.45, axis=0, mode="nearest")
    g[:, :2] = ndimage.gaussian_filter1d(g[:, :2], 0.65, axis=0, mode="nearest")
    g[:, 5:] = ndimage.gaussian_filter1d(g[:, 5:], 0.55, axis=0, mode="nearest")
    return g, np.asarray(openness), np.asarray(widths)


def listener_reference(faces, centers, openness, wave, yaw=None):
    """Avoid copying speech from H3's shared guide into a silent performer's reference."""
    samples, rate = sf.read(wave)
    if rate != 48000 or samples.ndim != 1 or len(samples) != len(faces) * 2000:
        raise ValueError("Expected one 48 kHz role guide per face")
    activity = np.max(np.abs(samples.reshape(len(faces), -1)), axis=1) > 0.002
    # Keep breaths and consonants within a line. Ease into and out of longer rests.
    speaking = ndimage.maximum_filter1d(activity.astype(float), size=5)
    rest = 1 - ndimage.gaussian_filter1d(speaking, 1.05, mode="nearest")
    points = np.asarray(centers)
    yaw = points[:, 0] - 47.5 if yaw is None else np.asarray(yaw)
    y, x = np.mgrid[:96, :96]
    ref = faces.copy()
    # Use quiet references at matching angles. A profile includes background at
    # the far cheek, which must never become a reference for a frontal view.
    blocks, count = ndimage.label(rest > 0.002)
    for j in range(1, count + 1):
        idx = np.flatnonzero(blocks == j)
        keys = {}
        for angle in np.unique(np.rint(yaw[idx] / 8).astype(int)):
            delta = abs(yaw - angle * 8)
            valid = np.flatnonzero(delta <= 6)
            cost = delta + 110 * openness + 0.018 * abs(np.arange(len(yaw)) - np.median(idx))
            keys[angle] = valid[np.argmin(cost[valid])]
        for i in idx:
            key = keys[round(yaw[i] / 8)]
            match = np.clip((10 - abs(yaw[key] - yaw[i])) / 5, 0, 1)
            if not match:
                continue
            mx, my = points[i]
            dx, dy = points[i] - points[key]
            shift = np.float32([[1, 0, dx], [0, 1, dy]])
            guide = cv2.warpAffine(faces[key], shift, (96, 96), borderMode=cv2.BORDER_REFLECT)
            d = np.sqrt(((x - mx) / 28) ** 2 + ((y - my - 1) / 17) ** 2)
            weight = (np.clip((1.29 - d) / 0.46, 0, 1) * rest[i] * match)[:, :, None]
            ref[i] = np.round(faces[i] * (1 - weight) + guide * weight).astype(np.uint8)
    return ref


def matrix(geo):
    cx, cy, w, h, roll, mx, my = geo
    c, s = np.cos(roll), np.sin(roll)
    M = np.array([[c * 96 / w, s * 96 / w, 0], [-s * 96 / h, c * 96 / h, 0]])
    M[:, 2] = 47.5 - M[:, :2] @ [cx, cy]
    # The jaw silhouette can move behind the lips on a turn. Move only the
    # sampling window (the inverse transform still restores the original pose).
    lip_x = M[0] @ [mx, my, 1]
    if abs(lip_x - 47.5) <= 86:
        M[0, 2] += np.clip(lip_x, 24, 71) - lip_x
    return M, M @ [mx, my, 1]


def locate(raw, n):
    rows = []
    for i, img in enumerate(raw):
        if i % 3 == 0 or i + 1 == len(raw):
            hits, _ = det.detect(img, max_num=0)
            # Accept exactly the requested cast, ignoring tiny background faces.
            boxes = roster.ordered_boxes(hits, n)
            if boxes is None:
                continue
            rows.append([i, *boxes.ravel()])
    if (
        len(rows) < len(raw) / 3 * 0.93
        or rows[0][0] > 3
        or rows[-1][0] < len(raw) - 4
        or max(np.diff([r[0] for r in rows])) > 6
    ):
        raise TrackingError("Missing or overlapping faces")
    rows = np.asarray(rows)
    out = np.stack([np.interp(np.arange(len(raw)), rows[:, 0], v) for v in rows[:, 1:].T], 1)
    out = out.reshape(len(raw), n, 4)
    print(
        "seen",
        len(rows),
        "face x span",
        np.round(np.percentile(out[:, :, [0, 2]].mean(2), [0, 100], axis=0), 1),
        flush=True,
    )
    return out


def speech_references(work, key):
    """Sample the same seat in the current job, only during that role's own lines."""
    role = roster.KEYS.index(key)
    for src in sorted(work.glob("take[0-9][0-9].mp4")):
        guide = work / f"{src.stem}-{key}.wav"
        if not guide.is_file():
            continue
        samples, rate = sf.read(guide)
        if samples.ndim != 1 or rate != 48000 or len(samples) % 2000:
            continue
        voiced = np.flatnonzero(np.max(np.abs(samples.reshape(-1, 2000)), axis=1) > 0.01)
        ids = set(voiced[3::8])
        if not ids:
            continue
        with av.open(str(src)) as clip:
            for index, frame in enumerate(clip.decode(video=0)):
                if index not in ids:
                    continue
                img = frame.to_ndarray(format="bgr24")
                hits, _ = det.detect(img, input_size=(320, 320), max_num=0)
                pair = roster.ordered_boxes(hits, 2)
                if pair is None or not (pair[0, 2] < pair[1, 0]):
                    continue
                pos, opened, widths = follow([img], [pair[role]])
                if not (0.115 <= opened[0] <= 0.29 and 26 < widths[0] < 36 and abs(pos[0, 4]) < 0.32):
                    continue
                mat, center = matrix(pos[0])
                if not (34 < center[0] < 61 and 63 < center[1] < 72):
                    continue
                face = cv2.warpAffine(img, mat, (96, 96), borderMode=cv2.BORDER_REFLECT)
                yield face, center, opened[0], widths[0]


def relaxed_guide(reference, centers, opened, widths, activity, candidates):
    """Condition inference on a relaxed expression when a tight grin conflicts with speech."""
    points = np.asarray(centers)
    # Use a continuous transition at the edge of a smile. Do not drive profiles
    # or a listener from an unrelated mouth position.
    front = np.clip((14 - abs(points[:, 0] - 47.5)) / 5, 0, 1)
    wide = np.clip((widths - 33.5) / 2.6, 0, 1)
    closed = np.clip((0.105 - opened) / 0.06, 0, 1)
    active = ndimage.maximum_filter1d(activity, size=5)
    amount = ndimage.gaussian_filter1d(front * wide * closed * active, 1.25)
    if np.max(amount) < 0.3:
        return reference
    # Pick one stable condition per take. A reference is never composited into the output.
    mid = np.median(points[amount >= 0.3, 0])
    best, score = None, np.inf
    for crop, center, opening, width in candidates:
        delta = abs(center[0] - mid)
        cost = delta + 40 * abs(opening - 0.20) + 0.75 * abs(width - 32.5)
        if delta < 9 and cost < score:
            best, score = (crop, center), cost
    if best is None:
        return reference
    y, x = np.mgrid[:96, :96]
    crop, center = best
    result = reference.copy()
    for i in np.flatnonzero((amount > 0.01) & active):
        mx, my = points[i]
        weight = amount[i] * np.clip((12 - abs(mx - center[0])) / 5, 0, 1)
        dx, dy = points[i] - center
        shift = np.float32([[1, 0, dx], [0, 1, dy + 1.4]])
        guide = cv2.warpAffine(crop, shift, (96, 96), borderMode=cv2.BORDER_REFLECT)
        d = np.sqrt(((x - mx) / 30) ** 2 + ((y - my - 1) / 16) ** 2)
        alpha = (np.clip((1.19 - d) / 0.40, 0, 1) * weight)[:, :, None]
        result[i] = np.rint(reference[i] * (1 - alpha) + guide * alpha).astype(np.uint8)
    return result


def replace_speech(raw, key, bboxes, wave, duo, relax=False):
    begin = time.monotonic()
    audio = mels(wave)
    if len(raw) != len(audio):
        raise ValueError("Guide and video lengths differ")
    positions, openness, widths = follow(raw, bboxes)
    if not np.isfinite(positions).all() or positions[:, 2:4].min() < 24:
        raise TrackingError("Inconsistent face crop")
    transforms, centers = zip(*(matrix(g) for g in positions))
    faces = np.stack(
        [
            cv2.warpAffine(img, M, (96, 96), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            for img, M in zip(raw, transforms)
        ]
    )
    print(
        key,
        "mouth span",
        np.round(np.percentile(centers, [1, 50, 99], axis=0), 1),
        "prep",
        round(time.monotonic() - begin, 1),
        flush=True,
    )
    reference = faces
    if duo:
        # Orientation before the crop window was shifted to include the mouth.
        axes = np.stack([np.cos(positions[:, 4]), np.sin(positions[:, 4])], axis=1)
        yaw = np.sum((positions[:, 5:] - positions[:, :2]) * axes, axis=1) * 96 / positions[:, 2]
        reference = listener_reference(faces, centers, openness, wave, yaw)
        samples, _ = sf.read(wave)
        talking = np.max(np.abs(samples.reshape(len(raw), -1)), axis=1) > 0.002
        if relax:
            reference = relaxed_guide(
                reference, centers, openness, widths, talking, speech_references(wave.parent, key)
            )
    target = reference.transpose(0, 3, 1, 2).astype(np.float32) / 255
    masked = faces.transpose(0, 3, 1, 2).astype(np.float32) / 255
    masked[:, :, 48:, :] = 0
    target = np.ascontiguousarray(np.concatenate((masked, target), 1))
    result = []
    net = load_mouth_model()
    for idx in range(0, len(raw), 8):
        pred = net.run(None, {"source": audio[idx : idx + 8], "target": target[idx : idx + 8]})[0]
        result.extend(np.clip(255 * pred.transpose(0, 2, 3, 1), 0, 255))
    print("lips ready", key, round(time.monotonic() - begin, 1), flush=True)
    correction = lip_detail.corrections(result, centers) if relax else None
    # Keep a natural closed-lip profile when the other actor has the floor.
    preserve = np.zeros(len(raw))
    if duo:
        listening = ~ndimage.maximum_filter1d(talking, size=7)
        side = np.clip((np.abs(np.asarray(centers)[:, 0] - 47.5) - 13) / 9, 0, 1)
        closed = np.clip((0.105 - openness) / 0.046, 0, 1)
        profile = np.clip((np.abs(yaw) - 49) / 11, 0, 1)
        preserve = ndimage.gaussian_filter1d(np.maximum(side * closed, profile) * listening, 1.25)
        if relax:
            still = np.clip((0.073 - openness) / 0.036, 0, 1) * listening
            preserve = np.maximum(preserve, ndimage.gaussian_filter1d(still, 1.35))
    Y, X = np.mgrid[:96, :96]
    for i, (r, face, M, src, xy) in enumerate(zip(result, faces, transforms, raw, centers)):
        mx, my = xy
        # Broad enough for a smile. Preserve chin contour, nose and upper face.
        d = np.sqrt(((X - mx) / 28) ** 2 + ((Y - my - 1) / 15.5) ** 2)
        alpha = np.clip((1.22 - d) / 0.49, 0.0, 1.0)
        alpha = (
            alpha
            * alpha
            * (3 - 2 * alpha)
            * np.clip((Y - 48) / 5, 0.0, 1.0)
            * np.clip((92 - Y) / 7, 0.0, 1.0)
        )
        # Feather out the patch at either edge on three-quarter turns.
        edge = np.clip(np.minimum(X, 95 - X) / 8.0, 0.0, 1.0)
        alpha *= edge * edge * (3.0 - 2.0 * edge) * (1.0 - preserve[i])
        border = (d > 0.86) & (d < 1.26) & (Y > 49) & (Y < 90)
        if not border.any() or not (3 < mx < 93 and 47 < my < 92):
            raise TrackingError("Lips outside crop")
        tint = np.median((face - r)[border], axis=0)
        r = r + 0.85 * np.clip(tint, -20, 20)
        r = r + 0.52 * (r - cv2.GaussianBlur(r, (0, 0), 0.92))
        if correction is not None:
            r += correction[i, :, :, None]
        inv = cv2.invertAffineTransform(M)
        left, top = np.maximum(
            np.floor(positions[i, 5:] - positions[i, 2:4] * [0.5, 0.36]).astype(int), [0, 0]
        )
        right, bottom = np.minimum(
            np.ceil(positions[i, 5:] + positions[i, 2:4] * [0.5, 0.36]).astype(int), [576, 1024]
        )
        inv[:, 2] -= [left, top]
        size = (int(right - left), int(bottom - top))
        mat = cv2.warpAffine(alpha.astype(np.float32), inv, size, flags=cv2.INTER_LINEAR)[:, :, None]
        patch = cv2.warpAffine(r, inv, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        back = src[top:bottom, left:right]
        back[:] = np.clip(back * (1 - mat) + patch * mat + 0.5, 0, 255).astype(np.uint8)


def process(work, key, people):
    script_file = work / "script.json"
    script = json.loads(script_file.read_text("utf8")) if script_file.is_file() else {}
    if people == 2 and script.get("template") == "cafe":
        if __package__:
            from . import native_duet
        else:
            import native_duet
        return native_duet.process(work, key, script, sys.modules[__name__])
    begin = time.monotonic()
    dest = work / "lips"
    dest.mkdir(exist_ok=True)
    with av.open(str(work / (key + ".mp4"))) as video:
        raw = [v.to_ndarray(format="bgr24") for v in video.decode(video=0)]
    if not raw:
        raise ValueError("Empty video")
    boxes = locate(raw, people)
    for i, k in enumerate(roster.KEYS[:people]):
        replace_speech(raw, k, boxes[:, i], work / f"{key}-{k}.wav", people > 1)
    # Hold the final reaction only after the speaker has finished the last line.
    if script:
        if script.get("freeze") and script.get("shot_directions") and key == max(script["shot_directions"]):
            times = json.loads((work / "timing.json").read_text("utf8"))
            start = max(script["freeze"], times[-1][1])
            first = len(raw) - round((script["duration"] - start) * 24)
            if 0 <= first < len(raw):
                raw[first:] = [raw[first]] * (len(raw) - first)
    name = dest / (key + ".mp4")
    tmp = dest / (key + "-writing.mp4")
    with av.open(str(tmp), "w") as f:
        stream = f.add_stream("libx264", rate=24)
        stream.width, stream.height = 576, 1024
        stream.pix_fmt = "yuv420p"
        stream.options = {"preset": "veryfast", "crf": "10", "threads": "4"}
        for i, src in enumerate(raw):
            vf = av.VideoFrame.from_ndarray(src, format="bgr24")
            vf.pts = i
            for packet in stream.encode(vf):
                f.mux(packet)
        for packet in stream.encode(None):
            f.mux(packet)
    tmp.replace(name)
    print("done", key, round(time.monotonic() - begin, 1), flush=True)


if __name__ == "__main__":
    job = Path(sys.argv[1]).resolve()
    take = sys.argv[2]
    try:
        process(job, take, int(sys.argv[3]))
    except TrackingError as exc:
        (job / (take + ".retry")).write_text(str(exc), encoding="utf8")
        raise
