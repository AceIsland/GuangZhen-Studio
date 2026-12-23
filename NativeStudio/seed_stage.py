"""轻舟的 SeedVR2 画面超分阶段。输入与输出均为 ComfyUI 的 IMAGE 帧序列。"""

DIT = "seedvr2_3b_int8_convrot.safetensors"
VAE = "seedvr2_ema_vae_fp16.safetensors"
TILES = dict(tile_size=512, overlap=128, temporal_size=64, temporal_overlap=8)


def layout(start=301):
    """供画布 column 辅助函数使用。每一行依次为节点编号、纵坐标、高度和标题。"""
    return [
        (386, "超分准备与分块", [
            (start,     105, 176, "放大至 1920 × 1080  ·  Lanczos"),
            (start + 2, 385,  68, "补齐画面和帧数"),
            (start + 1, 547,  94, "SeedVR2  ·  视频编解码模型"),
            (start + 3, 753, 201, "分块编码画面"),
            (start + 4, 1086, 170, "按时间分段  ·  每段 17 帧"),
        ]),
        (400, "SeedVR2 画面增强", [
            (start + 5, 105, 116, "SeedVR2  ·  3B INT8 超分模型"),
            (start + 6, 295,  85, "从原画面提取引导条件"),
            (start + 7, 460, 294, "逐段增强细节  ·  单步采样"),
            (start + 8, 830,  78, "衔接相邻片段"),
            (start + 9, 984, 193, "分块解码高清画面"),
            (start + 10, 1250, 121, "移除补帧和边缘填充  ·  保留原时长"),
        ]),
    ]


def add_seed(g, images, prefix="", start=301):
    """向 API 图中追加 11 个节点，返回高清图像端口。prefix 只用于节点标题。"""
    titles = {str(i): prefix + title for _, _, rows in layout(start)
              for i, _, _, title in rows}
    if titles.keys() & g.keys():
        raise ValueError("SeedVR2 节点编号与已有工作流冲突，请调整 start")

    def add(offset, kind, **inputs):
        key = str(start + offset)
        g[key] = {"class_type": kind, "inputs": inputs, "_meta": {"title": titles[key]}}
        return [key, 0]

    scaled = add(0, "ImageScale", image=images, upscale_method="lanczos",
                 width=1920, height=1080, crop="disabled")
    vae = add(1, "VAELoader", vae_name=VAE)
    padded = add(2, "SeedVR2Preprocess", resized_images=scaled)
    encoded = add(3, "VAEEncodeTiled", pixels=padded, vae=vae, **TILES)

    # temporal_overlap 以潜变量帧计，frames_per_chunk 以像素帧计。
    chunks = add(4, "SeedVR2TemporalChunk", latent=encoded, temporal_overlap=1,
                 chunking_mode="manual", **{"chunking_mode.frames_per_chunk": 17})
    model = add(5, "UNETLoader", unet_name=DIT, weight_dtype="default")
    positive = add(6, "SeedVR2Conditioning", model=model, vae_conditioning=chunks)
    sampled = add(7, "KSampler", model=model, seed=4090, steps=1, cfg=1.0,
                  sampler_name="euler", scheduler="simple", denoise=1.0,
                  positive=positive, negative=[positive[0], 1], latent_image=chunks)
    merged = add(8, "SeedVR2TemporalMerge", latents=sampled, temporal_overlap=[chunks[0], 1])
    decoded = add(9, "VAEDecodeTiled", samples=merged, vae=vae, **TILES)
    return add(10, "SeedVR2PostProcessing", images=decoded,
               original_resized_images=scaled, color_correction_method="none")
