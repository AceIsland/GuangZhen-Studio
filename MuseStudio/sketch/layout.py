"""One clock for the screenplay, speech, H3 cuts, captions and final mux."""

from math import ceil
import re
from typing import NamedTuple


class Shot(NamedTuple):
    key: str
    start: int
    seconds: int
    lines: tuple[str, ...]


def duration(value, idea=""):
    if value in ("", "auto", None):
        requested = re.search(r"(?:^|总长|时长|长度|做|拍|生成|一段|一个)\s*(\d{1,3})\s*秒", idea)
        if requested:
            value = requested.group(1)
        else:
            length = len(re.sub(r"\s+", "", idea))
            return 10 if length <= 45 else 15 if length <= 100 else 20 if length <= 190 else 30
    if type(value) is str and re.fullmatch(r"[0-9]{1,2}", value):
        value = int(value)
    if type(value) is not int or not 6 <= value <= 30:
        raise ValueError("成片时长请填写 6 至 30 的整数秒，留空则按想法自动选择。")
    return value


def shots(total):
    """Keep each inference at most six seconds, with one or two spoken cues."""
    total = duration(total)
    n = max(3, ceil(total / 3))
    count = max(3, ceil(n / 2))
    names = ["opening", *(f"part{i}" for i in range(1, count - 2)), "reaction", "ending"]
    lines = ["intro", "line", *(f"more{i}" for i in range(1, n - 2)), "punch"]
    result = []
    start = offset = 0
    for i, name in enumerate(names):
        end = offset + (2 if i < n - count else 1)
        stop = (total * end + (n - 1) // 2) // n
        result.append(Shot(name, start, stop - start, tuple(lines[offset:end])))
        start, offset = stop, end
    return result


def slots(total):
    for shot in shots(total):
        step = shot.seconds / len(shot.lines)
        for i, key in enumerate(shot.lines):
            yield key, shot.start + i * step, shot.start + (i + 1) * step


def capacity(span):
    # Manual lines may need a little more time than the automatically requested range.
    return min(15, round(span * 5))


class Schedule:
    """Independent dialogue and camera clocks for the two-person performance."""

    def __init__(self, script):
        self.script = script

    def slots(self, total):
        for t in self.script["turns"]:
            yield t["key"], t["start"], t["end"]

    def shots(self, total):
        reveal = self.script["reveal"]
        result = []
        for a, b in ((0, reveal), (reveal, total)):
            size = b - a
            count = 1 if size <= 7 else ceil(size / 6)
            for i in range(count):
                start = a + round(size * i / count)
                end = a + round(size * (i + 1) / count)
                if end == start:
                    continue
                lines = tuple(k for k, s, e in self.slots(total) if start <= s < end)
                result.append(Shot(f"take{len(result) + 1:02d}", start, end - start, lines))
        return result
