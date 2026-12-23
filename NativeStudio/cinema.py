"""ComfyUI-native H3 generation, timed narration, SeedVR2 and full-HD output."""
from pathlib import Path
import json
import sys
import time

from engine import ROOT, RUNTIME, OUT, worker, render, schema, write
from shots import make
from build import build, decode, FOLDER
from layout import layout, THEMES
import seed_stage

NAME = "03 轻舟 · H3 中文配音与高清放大"
LINE = "一叶纸船，载着晨光出发了。"


def graph():
    g = make("h3")
    def node(num,kind,**args):
        g[str(num)] = {"class_type":kind, "inputs":args}
        return [str(num),0]
    # The original graph already trims H3 video and sound to the chosen length.
    components = node(201, "GetVideoComponents",video=["14",0])
    line = node(202, "PrimitiveStringMultiline", value=LINE)
    mixed = node(203, "QingzhouSovitsMix", ambience=["201",1], narration=line, speed=1.0, water_db=-34)
    high = seed_stage.add_seed(g, components)
    final = node(204, "CreateVideo",images=high, audio=mixed, fps=24.,bit_depth="auto",
                 color_space="sRGB",chroma_subsampling="auto",codec="none")
    g["15"]["inputs"].update(video=final,filename_prefix="Qingzhou/H3_1080p")
    return g


def presentation():
    groups, places, notes = layout("h3")
    groups.pop()
    groups[0]["title"]="01   /   轻舟  ·  H3 有声短片"
    groups[4]["title"]="05   /   原片与环境声"
    places["101"].update(title="画面  ·  输入一个镜头和环境声",size=[432,157])
    places["106"].update(pos=[24,570],size=[432,74])
    places["6"].update(pos=[24,713],size=[432,104])
    places["110"].update(pos=[24,892],size=[432,476])
    places["112"]["title"]="原声音量  ·  保持 0 dB 即可"
    def place(n,x,y,w,h,label,theme):
        _,c,bg=THEMES[theme]
        places[str(n)]=dict(title=label,color=c,bgcolor=bg,pos=[x,y],size=[w,h])
    place(202,24,331,432,157,"旁白  ·  写中文台词，留空保留原声","jade")
    x=2509
    def column(width,title,rows,theme):
        nonlocal x
        groups.append(dict(id=len(groups)+1,title=f"{len(groups)+1:02}   /   "+title,
                           bounding=[x,0,width+48,1420],color=THEMES[theme][0],font_size=25,flags={}))
        for num,y,h,lbl in rows:
            place(num,x+24,y,width,h,lbl,theme)
        x+=width+103
    column(372,"本地配音",[
        (201,105,150,"读取定长画面与原声"),
        (203,360,264,"GPT-SoVITS  ·  中文女声与环境声混合"),
        (205,750,490,"旁白与混音指南"),
    ],"jade")
    for width,title,rows in seed_stage.layout():
        column(width,title,rows,"plum" if width==386 else "sand")
    column(532,"高清成片",[
        (204,105,205,"合成  ·  1080p / 24 帧每秒"),
        (15,402,583,"预览与保存  ·  H.264 / AAC"),
        (111,1080,266,"文件位置"),
    ],"jade")
    notes["110"]="""轻舟    /    本地有声短片

1    启动 Ollama，在上方分别写画面和旁白。
      画面框只写场景、动作、运镜与环境声。
      中文由 Qwen3-VL 处理，纯英文直接使用。

2    初次建议 4 秒，配 10 至 13 个汉字。
      调整随机种子可重拍。旁白留空时使用原声。

3    按 Ctrl + Enter 运行。请一次生成一条。
      按句号键查看整张画布，最后一列可看成片。

画面由 H3 生成，SeedVR2 负责放大与增强。
第六列可调旁白语速和环境声大小。"""
    notes["205"]="""GPT-SoVITS   /   v2ProPlus

使用本地合成的普通话女声作为音色参考。
生成只在本机进行，不需要常驻语音服务器。

语速 1.0 为常速。声音太慢可试 1.1。
建议先写一句话，让画面和人声留一点间隔。
台词过长时请缩短文案，或增加镜头秒数。

环境声默认约为 −34 dBFS。
想让水声更明显，可试 −30。
想让旁白更突出，可试 −38。

更换旁白时保留原来的画面描述与种子，
方便 ComfyUI 复用已缓存的画面。"""
    notes["111"]="""输出到 ComfyUI 的 output 文件夹

Qingzhou/H3_1080p_00001_.mp4

序号自动递增。视频分辨率为 1920 × 1080，
画面比例为 16∶9，帧率为 24 帧 / 秒。"""
    return groups,places,notes


def export(api,url):
    g=graph()
    types = schema(api,url,{n["class_type"] for n in g.values()},"cinema-schema.json")
    wf=build("h3-voice-seed",types,g,presentation())
    path=FOLDER / (NAME+".json")
    write(path,wf)
    check=RUNTIME/"user/default/workflows"
    check.mkdir(exist_ok=True,parents=True)
    write(check/path.name,wf)
    api_graph=decode(json.loads(path.read_text("utf8")))
    for i,n in g.items():
        assert n["inputs"]==api_graph[i]["inputs"], i
    print(path,len(wf["nodes"]),"nodes",len(wf["links"]),"links",flush=True)
    return api_graph,wf


if __name__=="__main__":
    preview="--ui" in sys.argv
    with worker(preview=preview,narration=True) as (api,url):
        graph_data,canvas=export(api,url)
        if preview:
            print(url,flush=True)
            done=RUNTIME/("finish-"+url.split(":")[-1])
            seen=set()
            for _ in range(900):
                if done.exists():
                    break
                for uid,task in api.get(url+"/history",timeout=40).json().items():
                    if uid not in seen:
                        seen.add(uid)
                        print(uid,task["status"]["status_str"],str(task["outputs"])[:320],flush=True)
                        write(RUNTIME/(uid+".json"),task["prompt"][2])
                time.sleep(2)
        elif "--export" not in sys.argv:
            render(api,url,graph_data,canvas)
