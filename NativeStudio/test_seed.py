"""Isolate SeedVR2 on the previously generated local H3 clip."""
import shutil
from engine import worker,render,schema,RUNTIME,OUT
from seed_stage import add_seed


if __name__=="__main__":
    name="H3_00002_.mp4"
    (RUNTIME/"input").mkdir(exist_ok=True,parents=True)
    shutil.copyfile(OUT/"Qingzhou"/name,RUNTIME/"input"/name)
    g={"1":{"class_type":"LoadVideo","inputs":{"file":name}},
       "2":{"class_type":"GetVideoComponents","inputs":{"video":["1",0]}}}
    images=add_seed(g,["2",0])
    g["3"]={"class_type":"CreateVideo","inputs":{"images":images,"audio":["2",1],"fps":24.}}
    g["4"]={"class_type":"SaveVideo","inputs":{"video":["3",0],"filename_prefix":"check/SeedVR2","format":"mp4","format.codec":"h264"}}
    with worker() as (api,url):
        render(api,url,g)
