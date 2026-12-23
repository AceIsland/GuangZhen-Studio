"""Chinese brief -> editable storyboard. Only a local Ollama model is used."""
from pathlib import Path
import json
import requests

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
OLLAMA = "http://127.0.0.1:11434/api"
MODEL = "qwen3-vl:8b-instruct"
EXAMPLE = "雨后清晨，一艘红色折纸船在浅水里缓缓漂过，水面倒映着金色晨光。微距低机位，伴有轻柔的雨滴声。"


def session():
    client = requests.Session()
    client.trust_env = False
    return client


def storyboard(idea, count=1, seconds=4, ratio="16:9"):
    if not isinstance(idea, str) or not 1 <= len(idea.strip()) <= 3000:
        raise ValueError("请输入 1 至 3000 字的创意。")
    if not 1 <= count <= 8 or not 4 <= seconds <= 30 or ratio not in ("16:9", "9:16", "1:1"):
        raise ValueError("请检查镜头数量、画幅和时长。")
    names = ["title", "prompt", "caption"]
    schema = {"type": "object", "properties": {"shots": {
        "type": "array", "minItems": count, "maxItems": count,
        "items": {"type": "object", "required": names,
                  "properties": {k: {"type": "string"} for k in names},
                  "additionalProperties": False}}}, "required": ["shots"], "additionalProperties": False}
    rules = f"""你是短片分镜师。根据创意写出刚好 {count} 个连贯镜头，每镜 {seconds} 秒，画幅 {ratio}。
只返回 JSON 对象，shots 数组的每个对象必须包含 title（中文短标题）、prompt（英文视频提示词）、caption（中文短字幕，最多 18 字）。
每条 prompt 用 50 至 95 个英文词独立描述主体的外貌、场景、连续动作、光线、机位及声音。
同一主体在各镜重复同样特征，不依赖上条提示词。保持时间地点与剧情连贯，一个镜头只用一个运镜动作。
不要把标题或字幕画在视频里。不要擅加对白。用户指定台词时保留原语言和原文。"""
    with session() as api:
        try:
            installed = api.get(OLLAMA + "/tags", timeout=5, allow_redirects=False).json()["models"]
            if not any(m["name"] == MODEL and not m.get("remote_host") and not m.get("remote_model")
                       for m in installed):
                raise ValueError(f"本机 Ollama 未提供 {MODEL}。可直接手写分镜。")
            payload = dict(model=MODEL, messages=[dict(role="system", content=rules),
                                                  dict(role="user", content=idea.strip())],
                           stream=False, format=schema, keep_alive=0,
                           options={"temperature": .32, "num_ctx": 6144, "num_predict": 3100})
            r = api.post(OLLAMA + "/chat", json=payload, timeout=(5, 240), allow_redirects=False)
            r.raise_for_status()
            result = json.loads(r.json()["message"]["content"])["shots"]
        except requests.RequestException as e:
            raise RuntimeError("本地 Ollama 请求失败。请确认已启动 Ollama，或直接手写分镜。") from e
        except (KeyError, json.JSONDecodeError, TypeError) as e:
            raise ValueError("模型未返回有效分镜，请精简创意后重试。") from e
    if not isinstance(result, list) or len(result) != count:
        raise ValueError("分镜数量与要求不一致，请重试。")
    return validate(result)


def validate(shots):
    if not isinstance(shots, list) or not 1 <= len(shots) <= 8:
        raise ValueError("一次请提供 1 至 8 个分镜。")
    clean = []
    for i, raw in enumerate(shots, 1):
        if not isinstance(raw, dict):
            raise ValueError("分镜格式有误。")
        fields = {}
        for name, maxlen in (("prompt", 4000), ("title", 100), ("caption", 180)):
            val = raw.get(name, "")
            if not isinstance(val, str) or len(val) > maxlen or "\x00" in val:
                raise ValueError(f"第 {i} 镜的 {name} 无效或过长。")
            fields[name] = " ".join(val.split())
        if not fields["prompt"]:
            raise ValueError(f"第 {i} 镜还没有提示词。")
        fields["title"] = fields["title"] or f"镜头 {i}"
        clean.append(fields)
    return clean


if __name__ == "__main__":
    plan = storyboard(EXAMPLE)
    (ROOT / "example.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(plan, ensure_ascii=True))
