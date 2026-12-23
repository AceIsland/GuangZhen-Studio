"""Fetch pinned public model files with size and SHA256 verification. Never replace weights."""
import hashlib
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests
from engine import MODELS, RUNTIME

SEED="https://huggingface.co/Comfy-Org/SeedVR2/resolve/a31b4bb015e3c4c5e0f518cfbe071c808e3929ce/"
WEIGHTS=[
    ("diffusion_models/seedvr2_3b_int8_convrot.safetensors",3458259704,"c3dec8bcc5916843a8a858572970597462e1f2dc598d6dfd818f6cd40f53a157"),
    ("vae/seedvr2_ema_vae_fp16.safetensors",501324814,"20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1")
]


def fetch(url,dst,length,sha):
    def check(path):
        if path.stat().st_size!=length:
            return False
        with path.open("rb") as f:
            return hashlib.file_digest(f,"sha256").hexdigest()==sha
    if dst.exists():
        if not check(dst):
            raise RuntimeError(f"Different existing file: {dst}")
        return
    pending=RUNTIME/"weights"
    pending.mkdir(exist_ok=True,parents=True)
    temp=pending/(sha+".part")
    for i in range(6):
        size=temp.stat().st_size if temp.exists() else 0
        if size==length:
            break
        try:
            with requests.get(url,headers={"Range":f"bytes={size}-"} if size else {},stream=True,timeout=(25,80)) as r:
                if not r.ok:
                    raise IOError(f"HTTP {r.status_code}")
                if r.status_code==206 and not r.headers.get("Content-Range","").startswith(f"bytes {size}-"):
                    raise IOError("Unexpected byte range")
                with temp.open("ab" if r.status_code==206 else "wb") as f:
                    for buf in r.iter_content(chunk_size=1024**2):
                        f.write(buf)
                        if f.tell()//(256*1024**2) != (f.tell()-len(buf))//(256*1024**2):
                            print(dst.name,f.tell()//1024**2,"MiB", flush=True)
        except (requests.RequestException, OSError) as err:
            print(dst.name,type(err).__name__,str(err)[:85].split('?')[0],flush=True)
            time.sleep(2+i)
    if not temp.is_file() or not check(temp):
        raise RuntimeError(f"Unverified or incomplete: {dst.name}")
    dst.parent.mkdir(exist_ok=True,parents=True)
    temp.rename(dst)
    print("Verified",dst,flush=True)


if __name__=="__main__":
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(fetch,SEED+name,MODELS/name,n,digest) for name,n,digest in WEIGHTS]
        for task in jobs:
            task.result()
