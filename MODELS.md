# 模型安装与校验

[回到工作台](README.md) · [完整清单](models.lock.json) · [下载与校验工具](tools/models.py)

清单记录参考安装的 68 个文件，含配置、分词器及模型分片。全部约 110.94 GB，包含不同入口的可选组件。每个文件有目标路径、字节数和 SHA-256。来自 Hugging Face 的文件还记录了发布仓库、固定版本及原始文件名。权重留在原发布方。

## 使用工具

在项目根目录打开 PowerShell，准备 Python 3.12。`list` 和 `check` 不联网。`fetch` 需要 `requests`，只下载明确选中的组。使用前请阅读相应模型卡和许可。

```powershell
$py = "$HOME\Documents\ComfyUI\.venv\Scripts\python.exe"
& $py -B -X utf8 tools/models.py list
& $py -B -X utf8 tools/models.py list h3 speech voice-match face
& $py -B -X utf8 tools/models.py fetch h3 speech voice-match
& $py -B -X utf8 tools/models.py check h3 speech voice-match face
```

`list 组名` 显示每个文件的目标路径及已核对的发布地址。`FETCH` 可以按需下载。`MANUAL` 需要自行安装，缺少时检查或下载命令会返回非零退出码。工具可续传中断的部分文件，只有大小和 SHA-256 一致才会安装。已存在的不同版本会被保留。路径可通过[环境变量](README.md#自定义路径)调整。不同缓存版本可能能运行，但不会被当作本清单的精确版本。

<a id="cafe"></a>
## 双人短剧

双人模板的基础模型共约 60.35 GB，使用个人音色另加约 2.49 GB。数字是文件大小，不代表显存要求。

| 组名 | 用途 | 来源 |
| --- | --- | --- |
| `h3` | H3 Turbo8 融合模型、编码器、音视频 VAE | [MATLOWAI](https://huggingface.co/MATLOWAI/minimax-h3-fused-turbo-int8-convrot)、[ethanfel](https://huggingface.co/ethanfel/Qwen3-VL-32B-Ultra-Heretic-H3-ComfyUI-INT8-ConvRot)、[Kijai](https://huggingface.co/Kijai/MiniMax-H3-experimental)、[Comfy-Org](https://huggingface.co/Comfy-Org/MiniMax-H3) |
| `speech` | 方言与角色配音 | [Qwen3-TTS 1.7B CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) |
| `voice-match` | 同一角色多句女声的音色参考与比较 | [Qwen3-TTS 1.7B Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) |
| `face` | 左右人脸与嘴部关键点 | 手动获取 [InsightFace buffalo_l](https://github.com/deepinsight/insightface/releases/tag/v0.7) |
| `personal` | 可选个人音色转换 | [Seed-VC](https://huggingface.co/Plachta/Seed-VC)、[CAMPPlus](https://huggingface.co/funasr/campplus)、[RMVPE](https://huggingface.co/lj1995/VoiceConversionWebUI)、[Whisper small](https://huggingface.co/openai/whisper-small)、[BigVGAN](https://huggingface.co/nvidia/bigvgan_v2_44khz_128band_512x) |

1. 安装支持 H3 的 ComfyUI，并保留适配显卡的 PyTorch。模型目录下应有 `diffusion_models`、`text_encoders`、`vae`。本工作流的 `minimax_h3_video_vae_int8_convrot.safetensors` 使用 Kijai 的 3,171,670,912 字节版本，同名文件可能不同。H3 及其衍生版本请核对[模型许可](https://huggingface.co/Comfy-Org/MiniMax-H3)。
2. 在独立虚拟环境中按 [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) 说明安装 CUDA 版 PyTorch、torchaudio 和 `qwen-tts`。参考版本为 `qwen-tts 0.1.1`、`transformers 4.57.3`。用 `GZ_SPEECH_PY` 指向该环境的 Python。语音进程离线加载，首次运行前先完成下载。
3. 阅读 [InsightFace 模型使用条件](https://github.com/deepinsight/insightface#license)。其预训练模型限非商业研究。按适用条款从 `buffalo_l.zip` 解出 `det_10g.onnx` 和 `1k3d68.onnx`，放在 ComfyUI 配置目录下的 `models/insightface/models/buffalo_l/`。这是人脸跟踪依赖，即使使用自然口型也需要。
4. 选择「我的音色」时，另装 [Seed-VC](https://github.com/Plachtaa/seed-vc)，使用包含 `inference.py` 的版本及独立 Python 环境。参考环境使用 Python 3.10。设置 `GZ_SEED_VC` 和 `GZ_VC_PY` 后执行 `fetch personal`。工具仅安装通用模型和离线缓存索引。自行提供获准使用的 WAV 参考声，设置 `GZ_VOICE_REFERENCE`。合成角色无需此步骤。
5. 个人音色试听可选。在 `MuseStudio/.runtime/voice-samples/` 下放置自行生成的 `beijing.wav`、`sichuan.wav` 或 `dongbei.wav`。这些文件不会参与角色音色比对。

## 自由编排、分镜与演唱

| 组名 | 配置 |
| --- | --- |
| `wav2lip` | 自由编排的多人镜头需要 [Wav2Lip](https://github.com/Rudrabha/Wav2Lip) 和 `face`。请先确认非商业用途限制，手动准备兼容的 [wav2lip_gan_96.onnx](https://github.com/facefusion/facefusion-assets/releases/tag/models-3.0.0)，放在 `MuseStudio/.runtime/`。咖啡厅双人模板不加载该模型。 |
| `ollama` | 安装 [Ollama](https://ollama.com/library/qwen3-vl:8b-instruct)，执行 `ollama pull qwen3-vl:8b-instruct` 并启动本机服务。用于单人短剧脚本、中文分镜及原生画布中的提示词改写。标签可能更新，清单记录的是参考安装的摘要。 |
| `ltx` | 在 [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) 按发布方要求申请访问。在 `list ltx` 中查到三个手动文件的固定版本和位置。`fetch ltx` 可安装 [DeepNeuralNerd 的文字编码器](https://huggingface.co/DeepNeuralNerd/Gemma-4-12B-it-uncensored-heretic-DeepNeuralNerd-LTX_2.5_ComfyUI)。本地文件名含字面的 `%20`，请保留清单中的名称。 |

照片演唱需要 `h3`、本地人像和自行选择的录音。上传的清唱直接作为原声，使用该入口不需要另装 TTS。

<a id="narration"></a>
## 03 号画布的旁白和超分

1. 安装 [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) 的 Windows 便携环境，确保根目录包含 `runtime/python.exe` 及 `GPT_SoVITS` 子目录，并设置 `GZ_GPT_SOVITS`。保留上游程序依赖的文本处理资源。
2. 执行 `fetch sovits seedvr2`，使用 [GPT-SoVITS v2ProPlus 组件](https://huggingface.co/lj1995/GPT-SoVITS) 和 [Comfy-Org/SeedVR2](https://huggingface.co/Comfy-Org/SeedVR2)。03 号还需要 `h3` 和 Ollama。
3. 在 `NativeStudio/voice/` 放置获准使用的 `reference.wav` 及逐字对应的 UTF-8 文件 `reference.txt`。也可装好 `speech` 后，在 Qwen3-TTS 环境中运行 `python NativeStudio/make_reference.py`，用 Vivian 预设在本机生成这对文件。
4. 将 `NativeStudio/voice` 复制为 ComfyUI 配置目录下的 `custom_nodes/qingzhou_gpt_sovits`，确认 `__init__.py` 与 `speak.py` 直接位于该目录。重启 ComfyUI，导入 03 号 JSON。若之前已经装过该节点，先检查现有目录和参考素材，避免覆盖。

## 使用边界

程序和下载清单不改变任何上游代码、模型、肖像或声音的许可。先确认具体版本适用于你的场景。请勿把参考录音、带身份信息的素材、下载令牌或整套缓存提交到公开仓库。
