# Image-Video-Generation-Server

AutoDL + GitHub + **ComfyUI 原生本地 MiniMax H3 / H3 Image**。复用社区镜像或从官方 PyTorch 镜像初始化。通过本地 HTTP API 执行原生节点图，不调用商业模型 API。

V0.2：HTTP、工作流构建和结果下载已通过模拟测试；尚未在真实 GPU 上验证。旧后端已经移除。

## 1. AutoDL 使用方式

优先选择带 MiniMax H3、H3 Image 权重和较新 ComfyUI 的社区镜像。确认镜像来源可信、Python/CUDA/Torch 版本及权重格式；不要随意安装不可信自定义节点。没有合适社区镜像也可选官方 PyTorch 基础镜像。

在 JupyterLab Terminal：

```bash
git clone https://github.com/Recycle1/Image-Video-Generation-Server.git
cd Image-Video-Generation-Server

# 三选一
bash bootstrap.sh --model image
bash bootstrap.sh --model video
bash bootstrap.sh --model both
```

已克隆旧版本时先执行 `git pull --ff-only`。

脚本先寻找常见 ComfyUI 安装路径（/root/ComfyUI、/root/autodl-tmp/ComfyUI、/workspace/ComfyUI 等），优先使用已有 venv 或指定 Python，不重装现有 Torch；不存在时才安装官方 ComfyUI。对于使用 Conda、非标准路径或其他用户的镜像，显式指定：

```bash
COMFY_DIR=/root/autodl-tmp/ComfyUI COMFY_PYTHON=/opt/conda/bin/python bash bootstrap.sh --model both
```

默认复用 8188 端口上已经运行的本地 ComfyUI；也可指定：

```bash
bash bootstrap.sh --model both --comfy-url http://127.0.0.1:8188 --skip-download
```

--skip-download 要求已具备选择的权重；缺失即报错。自定义 input 目录时用 --comfy-input-dir 指定实际目录；模型必须在 ComfyUI/models 内或其可识别的子目录。若使用额外模型路径，可将已下载权重链接到 models 对应文件夹。脚本不会停止社区镜像原有 ComfyUI 进程。若启动时发现缺少原生 MiniMax 节点，先在社区镜像的环境中更新官方 ComfyUI（或在确认兼容后设置 UPDATE_COMFYUI=1），不要盲目安装同名自定义节点。

| 参数 | 行为 |
|---|---|
| --model image/video/both | 默认 both；只下载选择的模型 |
| --video-variant fl2va/ref2va/fl2va+ref2va | 默认 fl2va；多参考选择 ref2va |
| --profile auto/quality/balanced/economy | auto 优先复用现有权重；quality BF16；balanced INT8；economy INT8 + lowvram |
| --download-only | 仅下载检查权重，不启动 GPU |
| --skip-download | 不下载，已有权重缺失时报错 |
| --comfy-dir /path | ComfyUI 安装目录（bootstrap 更推荐 COMFY_DIR） |
| --comfy-port 8188 | 自动启动 ComfyUI 的端口 |
| --comfy-url http://127.0.0.1:8188 | 接入已有本地服务 |
| --comfy-input-dir /path | 已有 ComfyUI 非默认 input 目录 |
| --port 6006 | HTTP 网关端口 |

使用 Comfy-Org 官方重打包权重，单文件按需下载至 ComfyUI/models，已存在文件直接复用；图像/视频尽量使用同一编码器。显存较低时自动选 INT8（需要兼容 CUDA/Torch/硬件），若社区镜像已有另一受支持精度的权重会优先复用。量化与 BF16 可能有质量差异。INT8 不兼容时使用兼容镜像或 --profile quality。BF16 原始精度也有硬盘、CPU 内存要求。

当前自动部署使用一个 GPU，由 ComfyUI 管理模型缓存与 offload；--num-gpus 仅支持 1，不自动实现多卡张量并行。24/32GB 卡建议 INT8 并预留足够 RAM，低显存不会保证全部尺寸/时长均可运行。显存大小和模型精度、生成分辨率、时长相关，首测建议 RTX PRO 6000 或更大显存。

普通实例推荐 DATA_DIR=/root/autodl-tmp/ai-generation；Pro 无独立数据盘，需要设置系统盘空间。模型如果放入预装 ComfyUI 的系统盘则会消耗系统盘，注意检查 df -h；不够可将 models 目录放到数据盘并配置链接。图像和视频结果也保留于 DATA_DIR/outputs，实例释放前必须下载。

## 2. 本地访问

PowerShell（用 AutoDL 实际 SSH 地址和端口替换）：

```powershell
ssh -N -o ExitOnForwardFailure=yes -L 6006:127.0.0.1:6006 -L 8188:127.0.0.1:8188 -p <SSH端口> root@<SSH地址>
```

浏览器打开 http://127.0.0.1:8188 使用原生 ComfyUI 图形工作流；Agent 请求 6006。网关默认绑定 loopback，并可用 API_TOKEN 环境变量设定 Bearer token。不要暴露无认证的 ComfyUI / 网关至公网。

```powershell
python client.py
python client.py --model video --first-frame character.png --prompt "Side view running cycle, fixed camera" --seconds 4
```

```python
from client import Client
c=Client()
job=c.image("Original cute monster, plain white background",size="2048x2048",seed=42)
c.wait(job,"monster.png")
job=c.video("Run in place, fixed camera",seconds=4,first_frame="monster.png",seed=42)
c.wait(job,"run.mp4")
```

| HTTP | 功能 |
|---|---|
| GET /health | 网关/后端状态 |
| GET /api/models | 模型和视频变体 |
| GET /api/gpu/status | GPU 显存 |
| POST /api/upload | bytes 上传，X-File-Ext 标记格式，单文件 <=30MB |
| POST /api/image/generate | prompt,size,seed |
| POST /api/image/edit | prompt,size,images 上传 ID 列表 |
| POST /api/video/generate | prompt,seconds,first_frame,last_frame,references,aspect_ratio,short_edge,seed,num_inference_steps |
| GET /api/task/{id} | queued/loading/running/completed/failed |
| GET /api/task/{id}/content | 下载 PNG / MP4 |

图像尺寸必须为 32 的倍数，最大面积 16777216；使用原生六步采样，无额外提示词增强模型。视频默认 20 步 (Comfy 原生非 Turbo 工作流)、24fps、短边 768、4–15 秒；帧数按 17k+5 对齐，实际时长略有偏差。FL2VA 支持首尾帧；Ref2VA 支持图片/视频/音频参考（视频参考请预先转为 24fps，默认只传画面）；暂不支持首尾帧和参考混合请求。结果下载经过 ComfyUI /history + /view。图像默认 PNG，视频 MP4。统一网关串行提交；手动在原生 UI 提交的任务也会进入 ComfyUI 队列。

## 3. 自动创建实例（可选）

AutoDL Pro 用户设置本地 AUTODL_TOKEN，输入官方或支持的镜像 UUID，默认仅显示计划、不消费：

```powershell
python autodl.py create --image <镜像UUID> --gpu pro6000-p --disk 200 --model both
```

确认收费、系统盘及镜像兼容性后再加 --confirm。社区镜像是否可用于 Pro API 需在控制台确认；不支持就手动创建普通实例，再执行 bootstrap.sh。Pro 自动启动命令使用 DATA_DIR=/root/ai-generation。单卡模式。磁盘参数并不保证足够，应根据模型实际大小增加；创建失败先检查控制台，不要盲目重试。

```powershell
python autodl.py status <实例ID>
python autodl.py connect <实例ID>
python autodl.py stop <实例ID> --confirm
python autodl.py release <实例ID> --confirm
```

释放前先关机并确认文件已下载。不会自动消费或删除实例。GitHub 不保存权重、密码和 Token。

## 4. 测试和来源

```bash
python -m unittest -v
bash -n bootstrap.sh
```

- [ComfyUI 官方项目](https://github.com/Comfy-Org/ComfyUI)
- [ComfyUI 官方 H3 视频节点](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy_extras/nodes_minimax_h3.py)
- [官方 H3 工作流](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_minimax_h3_t2v.json)
- [官方 H3 Image 工作流](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_minimax_h3_image_t2i.json)
- [Comfy-Org H3 模型权重](https://huggingface.co/Comfy-Org/MiniMax-H3)
- [Comfy-Org H3 Image 模型权重](https://huggingface.co/Comfy-Org/MiniMax-H3-Image)
- [AutoDL Pro API](https://www.autodl.com/docs/instance_pro_api/)

模型许可证适用，使用之前请仔细阅读。
