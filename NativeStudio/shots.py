"""Two single-shot workflows sharing the local Chinese prompt path."""
import sys
import h3_graph
from engine import ROOT

sys.path.insert(0, str(ROOT.parent / "MuseStudio"))
from plan import MODEL, EXAMPLE
import local_video

NAMES = {"ltx": "01 轻舟 · LTX-2.5", "h3": "02 轻舟 · MiniMax H3"}
SYSTEM = ("你是视频摄影师。将用户创意写成一个连续镜头的英文视频提示词，"
          "用 55 到 80 个英文单词描述主体、环境、动作、光线、机位和环境声。忠实于原文，不添加其他主体。"
          "如有明确的台词则逐字保留原语言，否则不要添加对白、解说或音乐。只输出英文提示词正文。")


def make(key, idea=EXAMPLE, duration=4, seed=4090):
    ltx = key == "ltx"
    prefix = "Qingzhou/" + ("LTX25" if ltx else "H3")
    g = (local_video if ltx else h3_graph).graph("", duration, "16:9", seed, prefix)

    def add(num, typ, **inputs):
        g[str(num)] = {"class_type":typ, "inputs":inputs}
        return [str(num), 0]

    raw = add(101, "PrimitiveStringMultiline", value=idea)
    connect = add(102, "OllamaConnectivityV2", url="http://127.0.0.1:11434", model=MODEL,
                  keep_alive=0, keep_alive_unit="minutes")
    prompt = add(103, "OllamaGenerateV2", connectivity=connect, system=SYSTEM, prompt=raw,
                 think=False, keep_context=False, format="text")
    detect = add(104, "RegexMatch", string=raw, regex_pattern="[㐀-䶿一-鿿]",
                 case_insensitive=False, multiline=False, dotall=False)
    text = add(105, "ComfySwitchNode", switch=detect, on_false=raw, on_true=prompt)
    seconds = add(106, "PrimitiveFloat", value=float(duration))
    expr = "ceil(a * 3) * 8 + 1" if ltx else "max(5, round(a * 24)) + (5 - (max(5, round(a * 24)) % 17)) % 17"
    add(107, "ComfyMathExpression", expression=expr, **{"values.a":seconds})
    frames = ["107",1]
    g["5"]["inputs"]["text" if ltx else "prompt"] = text
    g["9" if ltx else "5"]["inputs"].update(width=768, height=448, length=frames)
    if ltx:
        g["10"]["inputs"]["frames_number"] = frames
        g["20"]["inputs"]["video"] = add(109, "Video Slice", video=["19",0],
                                            start_time=0., duration=seconds, strict_duration=False)
    else:
        g["14"]["inputs"]["duration"] = seconds
    create = g["19" if ltx else "13"]["inputs"]
    create["images"] = add(108, "ImageCrop", image=create["images"], width=768, height=432, x=0, y=8)
    create["audio"] = add(112, "AudioAdjustVolume", audio=create["audio"], volume=0)
    create.update(bit_depth="auto", color_space="sRGB", chroma_subsampling="auto", codec="none")
    return g


if __name__ == "__main__":
    from engine import worker, schema, render
    with worker() as (api, url):
        kinds = {n["class_type"] for k in NAMES for n in make(k).values()}
        schema(api, url, kinds)
        for name in sys.argv[1:]:
            render(api, url, make(name))
