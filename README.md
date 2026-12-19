# Image-Video-Generation-Server

AutoDL + GitHub + MiniMax H3/H3 Image 本地推理部署项目。无需自建镜像，不使用 MiniMax 商业推理 API。通过 SSH 隧道从 Windows 调用统一 HTTP 接口。

**V0.1：部署代码和模拟 HTTP 测试已完成，尚未在真实 AutoDL GPU 验证。** 不保证任意 GPU/镜像兼容。请先用单模型、小任务跑通，后续锁定实测版本。

## 1. AutoDL 初始化

租用兼容 Python 3.11+、CUDA 13.x 的官方 PyTorch 镜像。SGLang 当前主分支依赖变化较快，优先选与官方安装文档匹配的版本（当前推荐 CUDA 13.4 / Torch 2.15）。这与基础镜像已带 Torch 不矛盾：脚本默认保留已有 Torch，若解析不兼容会中止，避免盲目重装。可用 SGLANG_SPEC 指定实测过的版本/commit；确实需要升级时明确设置 ALLOW_TORCH_UPGRADE=1。官方基础镜像还需 git、ffmpeg、venv 等工具。

普通容器数据盘建议至少 200GB（image）、250GB（video 单变体）、400–500GB（both），具体以权重版本、缓存和输出为准。双视频变体需要更多。Pro 实例无独立数据盘，应设置 DATA_DIR=/root/ai-generation 并扩容系统盘。租用前核对价格与主机内存，低显存 offload 可能需要 128–256GB 以上内存。首次建议高显存 NVIDIA GPU；24GB/32GB 候选配置未实测，不能保证 4K 或长视频。

在 JupyterLab Terminal 执行：

```bash
git clone https://github.com/Recycle1/Image-Video-Generation-Server.git
cd Image-Video-Generation-Server

bash bootstrap.sh --model image  # 只下载并部署生图
bash bootstrap.sh --model video  # 只下载并部署视频
bash bootstrap.sh --model both   # 两者，按需轮换
```

三选一，不是连续运行。默认 both。重新进入仓库可 git pull --ff-only 更新代码。脚本默认存储在 /root/autodl-tmp/ai-generation；自定义 DATA_DIR 环境变量可切换路径。启动过程中会下载权重、检查磁盘和 GPU；日志位于 DATA_DIR/logs。双模型服务首次任务会加载相应模型，切换时终止旧 SGLang 进程以释放 GPU 内存。为避免重复下载，Hugging Face 使用同一 HF_HOME；只有实际共享仓库/文件的权重才能复用。

常用参数：

| 参数 | 含义 |
|---|---|
| --model image/video/both | 选择模型 |
| --video-variant fl2va/ref2va/fl2va+ref2va | 文生视频及首尾帧/多参考/双变体，默认 fl2va |
| --num-gpus 1/2/4/8 | 默认单卡；自动多卡仅 80GB 级 GPU |
| --profile quality/balanced/economy | 原精度优先，economy 更积极 offload；balanced 当前等同 quality |
| --source auto/huggingface/modelscope | auto 默认 HF；HF_ENDPOINT 可设置可信镜像站；ModelScope 目前只支持视频 |
| --image-path /path / --video-path /path | 使用已准备好的本地原始格式权重（如公共模型库） |
| --load-mode auto/on-demand/resident | auto 单模型预加载，双模型按需切换；禁止双模型常驻 |
| --download-only | 仅下载，兼容无卡环境；安装依赖仍可能需要较大内存 |
| --lazy-download | 不预下载，由 SGLang 首次加载时拉取 |
| --port 6006 | 统一 HTTP 服务端口 |
| --dry-run | 检测 GPU 并打印命令，不下载/启动模型；可直接运行 python start.py --dry-run |

不同硬件策略：24/32GB 使用逐层 offload；48/64GB 视频仍尝试 offload；80/96GB 组件卸载由后端自动选择；141GB+ 可由后端使用常驻。自动策略不主动量化。主机 RAM、驱动、GPU 型号及实际空闲显存会影响结果；同一型号不同机房也可能不同。GPU 初始测试失败检查 logs 及 nvidia-smi；如需要针对特定 GPU 调整，在 profiles.py 修改。

## 2. Windows 本地 HTTP 调用

PowerShell（复制 AutoDL 给出的 SSH 主机和端口）：

```powershell
ssh -N -o ExitOnForwardFailure=yes -L 6006:127.0.0.1:6006 -p <SSH端口> root@<SSH地址>
```

保持窗口打开。默认服务仅绑定 127.0.0.1，不直接暴露公网。可在云端与本地设置同一 API_TOKEN 作为 Bearer 认证。不要把 token、SSH 密码或私有模型权重提交 GitHub。

另开 PowerShell，克隆本仓库或复制 client.py：

```powershell
python client.py
python client.py --model video --first-frame character.png --prompt "Side view running cycle, camera locked" --seconds 4
```

SDK 支持原生图片编辑、多参考（启动 ref2va），和首尾帧（启动 fl2va）。图片 6 步，视频默认 50 步、24fps、768 短边、4–15 秒。H3 Image 默认最小生成面积约 2048²，小尺寸输出是模型端缩放，做像素素材时需要后处理。

```python
from client import Client
c = Client()
job = c.image("Original 2D monster, white background", size="2048x2048", seed=42)
c.wait(job, "monster.png")
job = c.video("The character runs in place, fixed camera", seconds=4,
              first_frame="monster.png", seed=42)
c.wait(job, "run.mp4")
```

| HTTP | 功能 |
|---|---|
| GET /health | 网关状态，backend_ready 表示当前后端状态 |
| GET /api/models | 可用模型 |
| GET /api/gpu/status | 显存状态 |
| POST /api/upload | 原始文件 bytes；X-File-Ext 指定 .png/.jpg/.webp/.mp4/.wav/.mp3，单文件 <=30MB |
| POST /api/image/generate | JSON: prompt,size,seed 等 |
| POST /api/image/edit | JSON: prompt,size,images（上传 ID 数组） |
| POST /api/video/generate | JSON: prompt,seconds,first_frame,last_frame,references,aspect_ratio,seed 等 |
| GET /api/task/{id} | queued/loading/running/completed/failed |
| GET /api/task/{id}/content | 下载最终文件（PNG/MP4） |

任务串行执行，完成结果在切换模型之前复制至独立 outputs 目录。任务状态存于内存，重启后不会恢复队列；结果文件仍在磁盘直到释放实例。请通过 SDK 下载完成后再释放实例。

## 3. 自动新建实例（可选）

AutoDL 容器实例 Pro API 需要实名认证。设置本机环境变量 AUTODL_TOKEN，使用官方兼容镜像 UUID 和 GPU 规格 ID。以下命令默认预览请求，**不会创建收费实例**：

```powershell
python autodl.py create --image <官方镜像UUID> --gpu pro6000-p --disk 400 --model both
```

确认配置、价格及磁盘后才加 --confirm。实例启动命令自动从公开 GitHub 拉取并启动。注意官方 Pro API 文档列出的基础镜像可能较旧，必须自行确认兼容 UUID；Pro 不支持 API 无卡开机，且系统盘扩容会产生短期费用。创建失败不要盲目重试；先去控制台确认是否已创建。

```powershell
python autodl.py status <实例ID>
python autodl.py connect <实例ID>
python autodl.py stop <实例ID> --confirm
python autodl.py release <实例ID> --confirm
```

release 前需要先关机，且确认全部结果已下载；不会默认自动释放或自动消费。普通实例可以通过网页手动关机或释放。实例释放后不保存云端文件，无长期自定义镜像计划；以后从官方镜像 + 本仓库重新部署。如果长期复用，建议额外选择持久化 DATA_DIR。

## 4. 测试与参考

```bash
python -m unittest -v
bash -n bootstrap.sh
```

测试是 mock 模型执行，覆盖 GPU 策略、HTTP 上传、队列、任务状态和结果下载；不代表真实模型推理成功。

- [MiniMax H3 官方仓库](https://github.com/MiniMax-AI/MiniMax-H3)
- [H3 Image 权重](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image)
- [SGLang H3 部署配方](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/diffusion/MiniMax/MiniMax-H3.mdx)
- [SGLang H3 Image 部署配方](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/diffusion/MiniMax/MiniMax-H3-Image.mdx)
- [AutoDL Pro API](https://www.autodl.com/docs/instance_pro_api/)

使用模型前请阅读各自的权重许可证，商业用途及输出用途受其条款约束。
