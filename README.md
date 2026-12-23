# 光帧 · GuangZhen Studio

在 Windows 上用两张人像和一段中文对白制作竖屏短剧。选好角色和声音后，光帧会安排镜头、分别配音、对齐两人的口型，再加入分色字幕、配乐和音效。也可以直接在 ComfyUI 里打开随附的三套工作流。

[模型与下载](MODELS.md) · [工作台使用说明](MuseStudio/使用说明.md) · [ComfyUI 工作流](NativeStudio/workflows) · [文件校验清单](models.lock.json)

## 选择入口

| 想做什么 | 从哪里开始 | 主要组件 |
| --- | --- | --- |
| 6 至 30 秒双人同框短剧 | 光帧 → 咖啡厅双人同框 | H3、Qwen3-TTS、InsightFace。选个人音色时另用 Seed-VC |
| 单人、双人收尾或最多四人对话 | 光帧 → 自由编排 | H3、Qwen3-TTS。多人镜头使用 Wav2Lip |
| 用清唱带动照片演唱 | 光帧 → 照片演唱 | H3、本地人像和用户提供的人声 |
| 中文想法生成分镜，逐镜渲染 | 光帧 → 分镜创作 | Ollama、Qwen3-VL、LTX-2.5 |
| 生成单镜头或制作高清旁白短片 | ComfyUI → 导入 01、02 或 03 号工作流 | LTX-2.5 或 H3。03 号另用 GPT-SoVITS 和 SeedVR2 |

### 双人模板如何处理接话

```mermaid
flowchart LR
    A[照片 A / B 与分角色台词] --> B[逐句合成配音]
    B --> C[按角色比较女声候选]
    C --> D[两条独立人声与实测时间]
    D --> E[H3 双人同框镜头]
    E --> F[分角色调整开口时间]
    D --> F
    F --> G[分色字幕与音效]
    G --> H[竖屏 MP4 和 SRT]
```

双人模板保留生成镜头里的牙齿和嘴唇，通过选择原始帧调节时间。两人靠得太近时保留原来的动作节奏。侧脸、遮挡和快速对白仍可能影响同步。多句女声以本次任务的角色台词作参考，连续对白还会比较上一句的音色。

网页短剧输出为 1080 × 1920、24 fps，使用常规缩放。SeedVR2 超分在独立的 03 号 ComfyUI 工作流里。

## 第一次运行

仓库提供应用、工作流、模型下载器和校验清单。安装时请自行准备 Windows、支持所用模型的 NVIDIA GPU、ComfyUI 和独立的语音环境。先看[各功能的模型用量和使用条件](MODELS.md)，无需一次下载全部文件。

### 1. 启动本地网页

建议使用带 H3、LTX-2.5 及 SeedVR2 节点的 [ComfyUI](https://github.com/Comfy-Org/ComfyUI) 环境。参考配置为 Python 3.12、ComfyUI 0.49.0 和 PyTorch 2.10.0 CUDA 13.0。不同显卡需要匹配的 PyTorch 构建。下面的 PowerShell 命令使用 ComfyUI 已有的 Python 环境。

```powershell
git clone https://github.com/AceIsland/GuangZhen-Studio.git
Set-Location GuangZhen-Studio
$py = "$HOME\Documents\ComfyUI\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -B -X utf8 tools/models.py list
& $py -B -X utf8 MuseStudio/studio.py
```

打开 [127.0.0.1:60746](http://127.0.0.1:60746/#cafe)。也可运行 `MuseStudio/Start.cmd`。没有模型时可先预览界面与台词分配。服务器仅监听回环地址。网页服务启动后，另开 PowerShell 窗口执行下载命令，或先关闭服务再配置环境。

### 2. 跑通两人对话

1. 按[双人短剧安装说明](MODELS.md#cafe)准备 `h3`、`speech`、`voice-match` 和 `face`。先用合成音色试跑即可。
2. 上传两张清晰且获准使用的单人正脸照片。把 A 改为「方言男声」，B 选「温柔女声」。保留默认北京话，时长留空。
3. 在「输入段子」粘贴以下对白，展开「查看分配」后点「一键生成双人短剧」。

```text
《省钱秘诀》
A：我把购物软件都删了！
B：这回能省钱了吧？
A：嗯，改去楼下买了。
B：您这叫省运费！
```

在「最近项目」预览或下载。每个项目分别保存在 `MuseStudio/outputs/`。选「我的音色」前需配置个人参考录音和 Seed-VC。若要使用「照片演唱」，先把人像放到 `MuseStudio/.runtime/singer.png`。

### 3. 在 ComfyUI 使用原生工作流

直接拖入 [NativeStudio/workflows](NativeStudio/workflows) 里的 JSON。三套画布都使用 [comfyui-ollama](https://github.com/stavsap/comfyui-ollama) 的 V2 节点，参考版本 2.1.0。中文提示需要本地 Ollama 和 `qwen3-vl:8b-instruct`。

- **01** 使用 LTX-2.5 生成有声画面。
- **02** 使用 MiniMax H3 生成有声画面。
- **03** 使用 H3、中文旁白和 SeedVR2 生成 1920 × 1080 视频。先按[旁白安装说明](MODELS.md#narration)安装随仓库提供的 `qingzhou_gpt_sovits` 节点。

若使用 `NativeStudio/打开轻舟工作流.cmd`，先把三份 JSON 放进 ComfyUI 用户配置目录下的 `user/default/workflows/轻舟-本地视频/`，并安装 03 号需要的节点。此启动器使用本机端口 8193。

## 自定义路径

下表为 Windows 默认值。使用自定义目录时，在启动及下载模型前，在同一 PowerShell 会话里设置环境变量。示例为 `$env:GZ_COMFY_MODELS = 'E:\AI\models'`。保持 `MuseStudio` 和 `NativeStudio` 同级。

| 环境变量 | 默认值 |
| --- | --- |
| `GZ_COMFY_PROFILE` | `%USERPROFILE%\Documents\ComfyUI` |
| `GZ_COMFY_PY` | 配置目录下的 `.venv\Scripts\python.exe` |
| `GZ_COMFY_MAIN` | `%LOCALAPPDATA%\Comfy-Desktop\ComfyUI-Installs\ComfyUI\ComfyUI\main.py` |
| `GZ_COMFY_MODELS` | `%LOCALAPPDATA%\Comfy-Desktop\ComfyUI-Shared\models` |
| `GZ_HF_HUB` | `%USERPROFILE%\.cache\huggingface\hub` |
| `GZ_SPEECH_PY` | `%USERPROFILE%\speech-to-speech\.venv\Scripts\python.exe` |
| `GZ_SEED_VC` | `%USERPROFILE%\seed-vc` |
| `GZ_VC_PY` | Seed-VC 目录下的 `.venv\Scripts\python.exe` |
| `GZ_VOICE_REFERENCE` | `MuseStudio\.runtime\voice-reference.wav` |
| `GZ_GPT_SOVITS` | `%USERPROFILE%\GPT-SoVITS` |

## 数据与使用范围

- 默认视频生成在本机运行。模型下载会连接发布方。选择云端分镜并确认付费提交后，程序会将提示词和生成参数发给相应供应商。该入口是可选集成，使用前请自行核对 API 可用性和实际收费。
- 只使用获得授权的照片、录音和脚本。工作目录会保留台词、中间音轨、部分原始镜头和成片。`.runtime`、`outputs`、模型、参考音频和本地配置已加入忽略规则。分享派生项目之前仍需检查暂存内容。
- 仓库不含模型权重、个人照片、录音、密钥和历史成片。[模型指南](MODELS.md)列出第三方来源及用途限制。此处公开源代码供查阅，未另行授予开源许可证。

## 验证

在仓库根目录运行以下测试。应用测试使用临时文件、合成测试素材和回环服务，模型工具测试不需要 GPU。测试不覆盖全新电脑上的驱动安装和所有模型的推理。

```powershell
& $py -B -X utf8 -m unittest discover -s tools
Push-Location MuseStudio
& $py -B -X utf8 -m unittest discover -p 'test*.py'
Pop-Location
```
