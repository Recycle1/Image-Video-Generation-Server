"""Conservative native precision startup profiles; no silent quantization."""
import os, subprocess
from dataclasses import dataclass

@dataclass(frozen=True)
class GPU:
    name: str
    free_gib: float
    capacity_gib: float

def detect():
    csv = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.free,memory.total",
                                   "--format=csv,noheader,nounits"], text=True)
    gpus = [GPU(a.strip(), float(b)/1024, float(c)/1024)
            for a,b,c in (line.rsplit(",",2) for line in csv.strip().splitlines())]
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None:
        if not mask.strip(): return []
        if all(x.isdigit() for x in mask.split(",")):
            gpus = [gpus[int(i)] for i in mask.split(",")]
        else: raise ValueError("Use numeric CUDA_VISIBLE_DEVICES or leave unset")
    return gpus

def flags(kind, gpus, profile="quality", count=1):
    if not 1 <= count <= len(gpus):
        raise ValueError("GPU count exceeds visible devices")
    if count not in (1,2,4,8):
        raise ValueError("Only 1,2,4,8 GPUs supported in this recipe")
    free = min(g.free_gib for g in gpus[:count])
    capacity = min(g.capacity_gib for g in gpus[:count])
    if capacity < 20 or free < min(18, capacity*.8):
        raise ValueError("At least a mostly free 24GB-class NVIDIA GPU required")
    if count > 1:
        if free < 70:
            raise ValueError("Automatic multi-GPU only supports >=80GB-class GPUs; use one GPU or custom flags")
        return ["--num-gpus",str(count),"--ulysses-degree",str(count),"--performance-mode","speed"]
    opts = ["--num-gpus","1"]
    if kind == "image":
        if free < 45 or profile == "economy":
            opts += ["--component-residency","all=layerwise-offload",
                     "--layerwise-prefetch-size","transformer=1,text_encoder=1,video_vae=1",
                     "--minimax-h3-adaln-online","true","--pin-cpu-memory","false"]
        opts += ["--warmup-mode","off"]
    elif free < 70 or profile == "economy":
        opts += ["--performance-mode","memory","--layerwise-offload-components","dit,text_encoder,vae",
                 "--layerwise-resident-layers","video_vae=36"]
    return opts
