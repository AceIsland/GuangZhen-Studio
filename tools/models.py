"""List, verify or fetch a selected group of GuangZhen model files.

Only fetch() contacts the network. Verification always checks SHA-256.
No model code is imported and no personal inputs are scanned.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
HOME = Path.home()


def setting(key, default):
    return Path(os.getenv(key, default)).expanduser().absolute()


def roots():
    profile = setting("GZ_COMFY_PROFILE", HOME / "Documents/ComfyUI")
    desktop = setting("LOCALAPPDATA", HOME / "AppData/Local") / "Comfy-Desktop"
    return {
        "comfy": setting("GZ_COMFY_MODELS", desktop / "ComfyUI-Shared/models"),
        "hf": setting("GZ_HF_HUB", HOME / ".cache/huggingface/hub"),
        "face": profile / "models/insightface/models/buffalo_l",
        "vc": setting("GZ_SEED_VC", HOME / "seed-vc") / "checkpoints",
        "gpt": setting("GZ_GPT_SOVITS", HOME / "GPT-SoVITS") / "GPT_SoVITS/pretrained_models",
        "ollama": setting("OLLAMA_MODELS", HOME / ".ollama/models"),
        "runtime": ROOT / "MuseStudio/.runtime",
    }


def relative(name):
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
        raise ValueError("Invalid model path")
    if str(path) != name or not path.name:
        raise ValueError("Invalid model path")
    return path


def upstream(item):
    repo, rev = item["repo"], item["revision"]
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or not re.fullmatch(r"[a-f0-9]{40}", rev):
        raise ValueError("Expected a repository and an immutable revision")
    relative(repo)
    name = quote(str(relative(item["remote"])), safe="/")
    return f"https://huggingface.co/{repo}/resolve/{rev}/{name}"


def read_lock():
    data = json.loads((ROOT / "models.lock.json").read_text("utf8"))
    if data["format"] != 1:
        raise ValueError("Unsupported manifest")
    seen = set()
    for item in data["files"]:
        name = str(relative(item["path"]))
        key = (item["base"], name.casefold())
        if key in seen or item["base"] not in roots():
            raise ValueError(f"Invalid or duplicate destination {name}")
        if not re.fullmatch("[0-9a-f]{64}", item["sha256"]) or item["bytes"] <= 0:
            raise ValueError(f"Invalid digest or size {name}")
        if item["download"] or "repo" in item:
            upstream(item)
        seen.add(key)
    return data["files"]


def verified(path, item):
    if not path.is_file() or path.stat().st_size != item["bytes"]:
        return False
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest() == item["sha256"]


def cache_ref(base, item):
    """Seed-VC's offline hf_hub_download looks up refs/main before opening the snapshot."""
    if item["base"] != "vc":
        return None
    directory = (base / relative(item["path"])).parent
    while directory != base:
        if directory.parent.name == "snapshots" and directory.name == item["revision"]:
            ref = directory.parent.parent / "refs/main"
            if not ref.resolve().is_relative_to(base.resolve()):
                raise ValueError("Cache ref escapes model root")
            return ref
        directory = directory.parent
    raise ValueError("Missing snapshot directory")


def check_refs(files, locations, install=False):
    refs = {}
    for item in files:
        ref = cache_ref(locations[item["base"]], item)
        if ref is not None:
            refs[ref] = item["revision"]
    errors = 0
    for ref, revision in refs.items():
        if install and not ref.exists():
            ref.parent.mkdir(parents=True, exist_ok=True)
            with ref.open("x", encoding="ascii") as f:
                f.write(revision)
        if not ref.is_file() or ref.read_text("ascii").strip() != revision:
            print("Check Seed-VC cache revision (no overwrite):", ref, file=sys.stderr)
            errors += 1
    return errors


def fetch(item, dest, session):
    if not item["download"]:
        raise ValueError("This model requires manual installation")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Refusing to replace an existing file")
    dest.parent.mkdir(exist_ok=True, parents=True)
    part = dest.with_name("." + item["sha256"] + ".part")
    if part.is_symlink() or (part.exists() and (not part.is_file() or part.stat().st_nlink != 1)):
        raise ValueError("Unsafe partial download")
    offset = part.stat().st_size if part.exists() else 0
    size = item["bytes"]
    if offset < size:
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        with session.get(upstream(item), headers=headers, stream=True, timeout=(25, 180)) as response:
            if response.status_code == 206:
                if response.headers.get("Content-Range") != f"bytes {offset}-{size - 1}/{size}":
                    raise ValueError("Unexpected byte range")
            elif response.status_code == 200:
                offset = 0
            else:
                raise ValueError(f"HTTP {response.status_code} from model host")
            with part.open("ab" if offset else "wb") as file:
                for buf in response.iter_content(4 * 1024**2):
                    if file.tell() + len(buf) > size:
                        raise ValueError("Unexpected file size")
                    file.write(buf)
    if not verified(part, item):
        raise ValueError(f"Integrity check failed. Inspect the partial file {part.name} before retrying")
    # Neither operation replaces an existing destination.
    if os.name == "nt":
        part.rename(dest)
    else:
        os.link(part, dest)
        part.unlink()


def main(argv=None):
    files = read_lock()
    groups = sorted({item["group"] for item in files})
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("list", "check", "fetch"), nargs="?", default="list")
    parser.add_argument("groups", nargs="*", help="choose from " + ", ".join(groups))
    args = parser.parse_args(argv)
    if args.action == "fetch" and not args.groups:
        parser.error("Specify model groups explicitly. Run list first to check sizes.")
    if set(args.groups) - set(groups):
        parser.error("Unknown group. Choose from " + ", ".join(groups))
    selected = [row for row in files if not args.groups or row["group"] in args.groups]
    print(
        f"{len(selected)} files, {sum(x['bytes'] for x in selected) / 10**9:.3f} GB including manual files"
    )
    if args.action == "list" and not args.groups:
        for group in groups:
            rows = [x for x in selected if x["group"] == group]
            print(
                f"{group:14} {sum(x['bytes'] for x in rows) / 10**9:8.3f} GB   "
                f"{sum(x['download'] for x in rows):2}/{len(rows)} downloadable"
            )
        return 0

    session = None
    if args.action == "fetch":
        import requests

        session = requests.Session()
        session.trust_env = False
    errors = 0
    locations = roots()
    vc_ready = True
    try:
        for item in selected:
            base = locations[item["base"]]
            dest = base / relative(item["path"])
            if args.action == "list":
                print("FETCH" if item["download"] else "MANUAL", dest)
                if item.get("repo"):
                    print(" ", upstream(item))
                continue
            try:
                if dest.exists() or dest.is_symlink():
                    if not verified(dest, item):
                        raise ValueError(
                            "Existing file differs from the reference version. Left untouched."
                        )
                    print("OK", dest)
                    continue
                if args.action == "check" or not item["download"]:
                    print("MANUAL" if not item["download"] else "MISSING", dest)
                    if item["base"] == "vc":
                        vc_ready = False
                    errors += 1
                    continue
                if not dest.resolve().is_relative_to(base.resolve()):
                    raise ValueError("Destination escapes model root")
                print("FETCH", dest, flush=True)
                fetch(item, dest, session)
                print("OK", dest)
            except (OSError, ValueError) as exc:
                if item["base"] == "vc":
                    vc_ready = False
                # Network exceptions can include signed URLs. Report the type only.
                detail = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
                print(f"ERROR {dest} | {detail}", file=sys.stderr)
                errors += 1
    finally:
        if session is not None:
            session.close()
    if args.action == "list":
        return 0
    print(f"{len(selected) - errors}/{len(selected)} verified")
    if vc_ready:
        errors += check_refs(selected, locations, install=args.action == "fetch")
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
