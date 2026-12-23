"""Run a temporary local canvas, or replay each saved JSON via the loopback API."""
import json
import sys
import time
from engine import RUNTIME, worker, schema, render, write
from shots import NAMES, make
from build import save, FOLDER, decode

if __name__ == "__main__":
    with worker(preview="--ui" in sys.argv) as (api, url):
        schema(api, url, {n["class_type"] for key in NAMES for n in make(key).values()})
        save()
        if "--ui" in sys.argv:
            print(url, flush=True)
            stop = RUNTIME / ("finish-"+url.split(":")[-1])
            seen = set()
            for i in range(900):
                if stop.exists():
                    break
                for uid, job in api.get(url + "/history", timeout=30).json().items():
                    if uid not in seen:
                        seen.add(uid)
                        print(uid,job["status"]["status_str"],str(job["outputs"])[:330],flush=True)
                        write(RUNTIME / (uid+".json"), job["prompt"][2])
                time.sleep(2)
        else:
            for key in (sys.argv[1:] or NAMES):
                wf = json.loads((FOLDER / (NAMES[key]+".json")).read_text("utf8"))
                render(api, url, decode(wf), wf)
