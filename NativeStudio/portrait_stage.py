"""由首帧人像和独立人声构建本地 MiniMax H3 演唱片段。"""

if __package__:
    from . import h3_graph
else:
    import h3_graph


_PROMPT = (
    "一段连续拍摄的写实演唱视频。沿用首帧的头肩构图，镜头固定在视线高度，"
    "人物正对镜头自然演唱，目光柔和，双肩放松。嘴唇始终清晰可见，"
    "随人声中每个音节准确开合，辅音收唇、元音舒展，长音时自然保持口型，"
    "换气时嘴唇短暂放松，下颌随发音轻柔起伏。偶尔自然眨眼，头随节拍微微点动。"
    "保持首帧人物的五官、发型、肤质、服饰和上半身姿态，背景与光线始终稳定。"
    "全程同一景别，一镜到底，无字幕。"
)


def portrait(image, vocals, seconds, seed=4090, prefix="portrait/stage"):
    """返回 ComfyUI API 图。两个输入均为 ComfyUI input 下的文件名，从人声开头取指定秒数。"""
    seconds = float(seconds)
    # 复用已验证的 Turbo8 采样与 24 fps 裁切路径，首帧节点直接按 4:5 编码。
    g = h3_graph.graph(_PROMPT, seconds, "3:4", seed, prefix)
    g["16"] = {
        "class_type": "LoadImage",
        "inputs": {"image": str(image)},
        "_meta": {"title": "人像首帧"},
    }
    g["17"] = {
        "class_type": "LoadAudio",
        "inputs": {"audio": str(vocals)},
        "_meta": {"title": "独立演唱人声"},
    }
    g["18"] = {
        "class_type": "TrimAudioDuration",
        "inputs": {"audio": ["17", 0], "start_index": 0.0, "duration": seconds},
        "_meta": {"title": "截取本段人声"},
    }
    g["5"]["inputs"].update(first_frame=["16", 0], width=512, height=640)
    g["5"]["_meta"]["title"] = "首帧构图与演唱动作"
    # H3 按共同的时间轴分别加入图像和音频条件。引导节点只返回条件，不改变潜变量。
    g["19"] = {
        "class_type": "MiniMaxH3AddGuide",
        "inputs": {
            "positive": ["5", 0], "latent": ["5", 1], "frame_idx": 0,
            "audio_vae": ["4", 0], "audio": ["18", 0],
        },
        "_meta": {"title": "从首帧开始跟随人声"},
    }
    g["4"]["_meta"]["title"] = "人声编码模型"
    g["7"]["inputs"]["conditioning"] = ["19", 0]
    g["7"]["_meta"]["title"] = "人像与人声联合引导"
    g["10"]["_meta"]["title"] = "生成演唱动作"
    # 只解码生成画面，输出直接使用输入人声，避免重合成改变音色或时序。
    del g["12"]
    g["13"]["inputs"]["audio"] = ["18", 0]
    g["13"]["_meta"]["title"] = "合成画面与原始人声"
    return g
