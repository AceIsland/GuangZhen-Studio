"""在本地构建 MiniMax H3 原生文生有声视频工作流，不连接服务器。"""
import math

FPS = 24
MODEL = "minimax_h3_fused_refdelta_r1024_turbo8_mystic07_int8_convrot.safetensors"
ENCODER = "qwen3vl_32b_h3_ultra_uncensored_heretic_int8_convrot.safetensors"
VIDEO_VAE = "minimax_h3_video_vae_int8_convrot.safetensors"
AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"

# H3 画布两边都必须是 32 的倍数。宽屏与竖屏取接近目标比例的轻量尺寸。
SIZES = {
    "16:9": (768, 448),
    "9:16": (448, 768),
    "1:1": (576, 576),
    "4:3": (640, 480),
    "3:4": (480, 640),
    "3:2": (672, 448),
    "2:3": (448, 672),
}


def dimensions(ratio):
    key = str(ratio).strip().replace("：", ":").replace("∶", ":")
    if key not in SIZES:
        raise ValueError("不支持的画幅，请使用 " + "、".join(SIZES))
    return SIZES[key]


def frame_count(seconds):
    """H3 的原生帧数为 17k + 5。向上对齐后再同步裁切音视频。"""
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("时长必须是正数")
    length = 5 + 17 * math.ceil((seconds * FPS - 5) / 17)
    if length > 3600:
        raise ValueError("对齐后的帧数超出 H3 节点上限")
    return length


def graph(prompt, seconds, ratio, seed, prefix):
    """返回可直接放入 ComfyUI /prompt 请求的 prompt 字段的节点字典。"""
    seconds = float(seconds)
    width, height = dimensions(ratio)

    def node(kind, title, **inputs):
        return {"class_type": kind, "inputs": inputs, "_meta": {"title": title}}

    return {
        "1": node("UNETLoader", "H3 八步融合模型", unet_name=MODEL, weight_dtype="default"),
        "2": node("CLIPLoader", "文字编码器", clip_name=ENCODER, type="minimax", device="default"),
        "3": node("VAELoader", "视频解码模型", vae_name=VIDEO_VAE),
        "4": node("VAELoader", "音频解码模型", vae_name=AUDIO_VAE),
        # 不接首帧或尾帧时，原生节点走纯文本路径，同时生成音频和视频潜变量。
        "5": node("MiniMaxH3ImageToVideo", "描述画面、动作和声音",
                  clip=["2", 0], vae=["3", 0], prompt=prompt,
                  width=width, height=height, length=frame_count(seconds)),
        "6": node("RandomNoise", "随机种子", noise_seed=int(seed)),
        "7": node("BasicGuider", "文本引导", model=["1", 0], conditioning=["5", 0]),
        "8": node("KSamplerSelect", "采样器", sampler_name="res_multistep"),
        "9": node("BasicScheduler", "八步调度", model=["1", 0],
                  scheduler="simple", steps=8, denoise=1.0),
        "10": node("SamplerCustomAdvanced", "同步生成画面与声音",
                   noise=["6", 0], guider=["7", 0], sampler=["8", 0],
                   sigmas=["9", 0], latent_image=["5", 1]),
        # H3 视频 VAE 已在内部按时间和空间分块。两个解码节点分别取嵌套潜变量中的相应分量。
        "11": node("VAEDecode", "解码画面", samples=["10", 0], vae=["3", 0]),
        "12": node("VAEDecodeAudio", "解码声音", samples=["10", 0], vae=["4", 0]),
        "13": node("CreateVideo", "合成有声视频", images=["11", 0], audio=["12", 0], fps=float(FPS)),
        "14": node("Video Slice", "裁切到指定时长", video=["13", 0],
                   start_time=0.0, duration=seconds, strict_duration=False),
        "15": node("SaveVideo", "保存 MP4 视频", video=["14", 0],
                   filename_prefix=str(prefix), format="mp4", **{"format.codec": "h264"}),
    }
