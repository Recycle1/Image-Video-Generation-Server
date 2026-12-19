"""Native local ComfyUI H3 graphs and weight selection; no paid partner nodes."""
import json, math, os, secrets, shutil, time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

VIDEO_REPO="Comfy-Org/MiniMax-H3"
IMAGE_REPO="Comfy-Org/MiniMax-H3-Image"

def plan(kinds, variant, profile):
    # Native precision higher-memory mode; official Comfy repacks for lower memory.
    quality=profile=="quality"
    encoder="qwen3vl_32b_minimax_h3_"+("bf16" if quality else "int8_convrot")+".safetensors"
    result={"encoder":(VIDEO_REPO,"text_encoders/"+encoder)}
    if "image" in kinds:
        result["image"]=(IMAGE_REPO,"diffusion_models/minimax_h3_image_pruned_"+("bf16" if quality else "int8_convrot")+".safetensors")
        result["image_vae"]=(IMAGE_REPO,"vae/minimax_h3_image_vae_fp16.safetensors")
    if "video" in kinds:
        for task in ("fl2va","ref2va"):
            if task in variant:
                # Full BF16 is published for both variants; INT8 pruned recipe from official templates.
                result[task]=(VIDEO_REPO,"diffusion_models/minimax_h3_"+task+("_bf16" if quality else "_pruned_int8_convrot")+".safetensors")
        result["video_vae"]=(VIDEO_REPO,"vae/minimax_h3_video_vae_"+("fp16" if quality else "int8_convrot")+".safetensors")
        result["audio_vae"]=(VIDEO_REPO,"vae/minimax_h3_audio_vae_fp32.safetensors")
    return result

def locate(models, path):
    rel=Path(path); direct=models/rel
    if direct.is_file() and direct.stat().st_size>1024*1024: return rel.name
    directory=models/rel.parent
    for f in directory.rglob(rel.name):
        if f.is_file() and f.stat().st_size>1024*1024: return f.relative_to(directory).as_posix()
    return None

def choose_profile(models,kinds,variant,profile,free):
    if profile!="auto": return profile
    # Reuse complete known sets in community images before fetching new weights.
    for candidate in ("quality","balanced"):
        if all(locate(models,p) for _,p in plan(kinds,variant,candidate).values()):
            return candidate
    return "quality" if free>=90 else "balanced"

def prefer_existing(models,manifest,profile):
    if profile!="auto": return manifest
    result=dict(manifest)
    # Official video template uses this alternative compact encoder.
    if not locate(models,result["encoder"][1]):
        for alt in ("int8_convrot","nvfp4_awq","bf16"):
            path="text_encoders/qwen3vl_32b_minimax_h3_"+alt+".safetensors"
            if locate(models,path):
                result["encoder"]=(VIDEO_REPO,path); break
    # Reuse known installed precision variants rather than duplicate weights.
    for key in ("image","fl2va","ref2va","video_vae"):
        if key not in result or locate(models,result[key][1]): continue
        for mode in ("balanced","quality"):
            other=plan(["image","video"],"fl2va+ref2va",mode).get(key)
            if other and locate(models,other[1]):
                result[key]=other; break
    return result

def prepare(models,manifest,download=True,available=None):
    result={}
    for key,(repo,path) in manifest.items():
        name=locate(models,path)
        if not name and available:
            choices=available.get(Path(path).parent.name,[])
            name=next((x for x in choices if Path(x).name==Path(path).name),None)
        if not name:
            if not download: raise RuntimeError("Missing weight: "+path)
            from huggingface_hub import hf_hub_download
            print("Downloading",repo,path,flush=True)
            hf_hub_download(repo_id=repo,filename=path,local_dir=models)
            name=locate(models,path)
            if not name: raise RuntimeError("Downloaded weight missing: "+path)
        else: print("Reusing",name,flush=True)
        result[key]=name
    return result

def node(graph,key,kind,**inputs):
    graph[str(key)]={"class_type":kind,"inputs":inputs}
    return [str(key),0]

def dimensions(size):
    w,h=map(int,size.lower().split("x"))
    if min(w,h)<32 or max(w,h)>8192 or w*h>16777216 or w%32 or h%32:
        raise ValueError("Image dimensions must be multiples of 32; max area 16777216")
    return w,h

def video_dimensions(ratio,short=768):
    ratios={"16:9":16/9,"9:16":9/16,"1:1":1,"4:3":4/3,"3:4":3/4,"21:9":21/9}
    if ratio=="auto": ratio="16:9"
    if ratio not in ratios or short not in (480,576,640,768): raise ValueError("Invalid aspect_ratio/short_edge")
    r=ratios[ratio]
    w,h=(short*r,short) if r>=1 else (short,short/r)
    factor=min(1,1344/max(w,h))
    return max(32,round(w*factor/32)*32),max(32,round(h*factor/32)*32)

def build_image(params,wts,refs,prefix):
    g={}; w,h=dimensions(params["size"]); seed=params.get("seed",secrets.randbits(53))
    model=node(g,1,"UNETLoader",unet_name=wts["image"],weight_dtype="default")
    clip=node(g,2,"CLIPLoader",clip_name=wts["encoder"],type="minimax",device="default")
    vae=node(g,3,"VAELoader",vae_name=wts["image_vae"])
    kw=dict(clip=clip,vae=vae,prompt=params["prompt"],width=w,height=h)
    for i,filename in enumerate(refs):
        kw[f"images.image_{i}"]=node(g,100+i,"LoadImage",image=filename)
    positive=node(g,4,"MiniMaxH3ImageConditioning",**kw)
    negative=node(g,5,"ConditioningZeroOut",conditioning=positive)
    latent=node(g,6,"KSampler",model=model,positive=positive,negative=negative,
        latent_image=["4",1],seed=seed,steps=6,cfg=1,sampler_name="euler",scheduler="simple",denoise=1)
    decoded=node(g,7,"VAEDecode",samples=latent,vae=vae)
    node(g,8,"SaveImage",images=decoded,filename_prefix=prefix)
    return g

def build_video(params,wts,conditions,prefix):
    g={}; target=params["target"]; w,h=video_dimensions(target["aspect_ratio"],target["short_edge"])
    frames=round(params["seconds"]*24); frames+= (5-frames%17)%17
    task="ref2va" if params["task"]=="ref2va" else "fl2va"
    model=node(g,1,"UNETLoader",unet_name=wts[task],weight_dtype="default")
    clip=node(g,2,"CLIPLoader",clip_name=wts["encoder"],type="minimax",device="default")
    vae=node(g,3,"VAELoader",vae_name=wts["video_vae"])
    audio=node(g,4,"VAELoader",vae_name=wts["audio_vae"])
    kw=dict(clip=clip,vae=vae,prompt=params["prompt"],width=w,height=h,length=frames)
    counts={"image":0,"audio":0,"video":0}
    for i,(c,filename) in enumerate(conditions):
        typ=c["type"]; idx=100+i*3
        if c["role"]=="keyframe":
            if task=="ref2va": raise ValueError("Mixed reference + keyframe not supported by native graph")
            kw["first_frame" if c["frame_index"]==0 else "last_frame"]=node(g,idx,"LoadImage",image=filename)
        elif typ=="image":
            j=counts[typ]; counts[typ]+=1
            kw[f"ref_images.ref_image_{j}"]=node(g,idx,"LoadImage",image=filename)
        elif typ=="audio":
            j=counts[typ]; counts[typ]+=1
            kw[f"ref_audios.ref_audio_{j}"]=node(g,idx,"LoadAudio",audio=filename)
        elif typ=="video":
            # Standard ComfyUI video decomposition; source must be 24fps.
            j=counts[typ]; counts[typ]+=1
            video=node(g,idx,"LoadVideo",file=filename)
            kw[f"ref_videos.ref_video_{j}"]=node(g,idx+1,"GetVideoComponents",video=video)
            if c.get("include_audio"): kw[f"ref_video_audios.ref_video_audio_{j}"]=[str(idx+1),1]
    if task=="ref2va": kw.update(audio_vae=audio,ref_image_size="match")
    pos=node(g,5,"MiniMaxH3ReferenceToVideo" if task=="ref2va" else "MiniMaxH3ImageToVideo",**kw)
    noise=node(g,6,"RandomNoise",noise_seed=params.get("seed",secrets.randbits(53)))
    guider=node(g,7,"BasicGuider",model=model,conditioning=pos)
    sampler=node(g,8,"KSamplerSelect",sampler_name="res_multistep")
    sigmas=node(g,9,"BasicScheduler",model=model,scheduler="simple",steps=params["num_inference_steps"],denoise=1)
    latent=node(g,10,"SamplerCustomAdvanced",noise=noise,guider=guider,sampler=sampler,sigmas=sigmas,latent_image=["5",1])
    images=node(g,11,"VAEDecode",samples=latent,vae=vae)
    sound=node(g,12,"VAEDecodeAudio",samples=latent,vae=audio)
    video=node(g,13,"CreateVideo",images=images,audio=sound,fps=24)
    node(g,14,"SaveVideo",video=video,filename_prefix=prefix,format="mp4",**{"format.codec":"h264","codec":"h264"})
    return g

class Comfy:
    def __init__(self,url,input_dir,timeout):
        self.url=url.rstrip("/"); self.input_dir=Path(input_dir); self.timeout=timeout
    def request(self,path,body=None,timeout=30):
        if body is not None:
            body=json.dumps(body).encode()
        with urlopen(Request(self.url+path,body,{"Content-Type":"application/json"}),timeout=timeout) as r: return r.read()
    def json(self,path,body=None): return json.loads(self.request(path,body))
    def stage(self,path):
        dest=self.input_dir/"h3_gateway"/path.name; dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists(): shutil.copy2(path,dest)
        return "h3_gateway/"+path.name
    def run(self,graph,kind,dest):
        response=self.json("/prompt",{"prompt":graph})
        if response.get("node_errors") or not response.get("prompt_id"):
            raise RuntimeError(str(response))
        pid=response["prompt_id"]; until=time.monotonic()+self.timeout
        while time.monotonic()<until:
            result=self.json("/history/"+pid).get(pid)
            if result:
                status=result.get("status",{})
                if status.get("status_str")=="error": raise RuntimeError(str(status))
                if status.get("completed") or status.get("status_str")=="success":
                    outputs=result.get("outputs",{})
                    for output in [outputs.get("8" if kind=="image" else "14",{})]:
                        for group in output.values():
                            if not isinstance(group,list): continue
                            for item in group:
                                if not isinstance(item,dict) or "filename" not in item: continue
                                ext=Path(item["filename"]).suffix.lower()
                                if ext!=(".png" if kind=="image" else ".mp4"): continue
                                data=self.request("/view?"+urlencode({k:item.get(k,"") for k in ("filename","subfolder","type")}),timeout=self.timeout)
                                tmp=dest.with_suffix(".part"); tmp.write_bytes(data); tmp.replace(dest); return
                    raise RuntimeError("Completed workflow has no expected PNG/MP4 output")
            time.sleep(2)
        raise TimeoutError("ComfyUI task timed out; inspect native queue")
