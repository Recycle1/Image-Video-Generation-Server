"""Detect NVIDIA GPUs; ComfyUI handles native model allocation and offload."""
import os,subprocess
from dataclasses import dataclass
@dataclass(frozen=True)
class GPU:
    name:str
    free_gib:float
    capacity_gib:float
def detect():
    csv=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.free,memory.total","--format=csv,noheader,nounits"],text=True)
    gpus=[GPU(a.strip(),float(b)/1024,float(c)/1024) for a,b,c in (l.rsplit(",",2) for l in csv.strip().splitlines())]
    mask=os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None:
        if not mask.strip(): return []
        if not all(x.isdigit() for x in mask.split(",")): raise ValueError("Use numeric CUDA_VISIBLE_DEVICES or leave unset")
        gpus=[gpus[int(i)] for i in mask.split(",")]
    return gpus[:1]
