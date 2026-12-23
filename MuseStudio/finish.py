"""Join fixed-length clips on disk and write optional UTF-8 subtitles."""
from pathlib import Path
import subprocess

import av
import imageio_ffmpeg


def inspect_media(path):
    with av.open(str(path)) as src:
        if not src.streams.video:
            raise ValueError("文件中没有视频流。")
        stream = src.streams.video[0]
        fps = float(stream.average_rate or 0)
        seconds = float(stream.duration * stream.time_base) if stream.duration else (src.duration or 0) / av.time_base
        if next(src.decode(video=0), None) is None:
            raise ValueError("视频没有可读取的画面。")
        return dict(width=stream.width, height=stream.height, seconds=round(seconds, 3),
                    fps=round(fps, 2), audio=bool(src.streams.audio))


def srt_time(s):
    return f"{s//3600:02d}:{s//60%60:02d}:{s%60:02d},000"


def assemble(folder: Path, shots, seconds):
    args = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-y"]
    lines, filters, streams = [], [], []
    for i, shot in enumerate(shots):
        path = folder / f"shot-{i+1:02d}.mp4"
        info = inspect_media(path)
        if info["seconds"] < seconds - .16:
            raise ValueError(f"镜头 {i+1} 长度不足，请检查原片。")
        args += ["-i", str(path)]
        pad = {(576, 320): "pad=576:324:0:2,", (320, 576): "pad=324:576:2:0,"}
        exact = pad.get((info["width"],info["height"]), "")
        filters.append(f"[{i}:v:0]fps=24,trim=duration={seconds},setpts=PTS-STARTPTS,{exact}setsar=1,format=yuv420p[v{i}]")
        source = f"[{i}:a:0]" if info["audio"] else "anullsrc=r=48000:cl=stereo,"
        filters.append(f"{source}aresample=48000,aformat=channel_layouts=stereo,apad,atrim=duration={seconds},asetpts=PTS-STARTPTS[a{i}]")
        streams.append(f"[v{i}][a{i}]")
        if shot.get("caption"):
            lines.append(f"{len(lines)+1}\n{srt_time(i*seconds)} --> {srt_time((i+1)*seconds)}\n{shot['caption']}\n")
    filters.append("".join(streams) + f"concat=n={len(shots)}:v=1:a=1[v][a]")
    if lines:
        (folder / "captions.srt").write_text("\n".join(lines), encoding="utf-8-sig")
        args += ["-i", "captions.srt"]
    args += ["-filter_complex", ";".join(filters), "-map", "[v]", "-map", "[a]"]
    if lines:
        args += ["-map", f"{len(shots)}:s:0", "-c:s", "mov_text", "-metadata:s:s:0", "language=zho"]
    args += ["-r:v", "24", "-fps_mode:v", "cfr", "-c:v", "libx264", "-crf", "17", "-preset", "veryfast", "-c:a", "aac",
             "-b:a", "192k", "-movflags", "+faststart", "assembled.mp4"]
    result = subprocess.run(args, cwd=folder, capture_output=True, timeout=1200,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        raise RuntimeError("合成失败 " + result.stderr.decode("utf8", "replace")[-500:])
    info = inspect_media(folder / "assembled.mp4")
    if abs(info["seconds"] - len(shots)*seconds) > .1:
        raise ValueError("合成时长不符，原始镜头已保留。")
    (folder / "assembled.mp4").replace(folder / "final.mp4")
    return info
