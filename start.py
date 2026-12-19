"""AutoDL deploy launcher + local-only HTTP task gateway."""
import argparse, json, os, queue, re, secrets, shutil, signal, subprocess, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from profiles import detect
from comfy_backend import Comfy, plan, prepare, choose_profile, prefer_existing, build_image as image_graph, build_video as video_graph, dimensions

MODELS = {"image":"MiniMaxAI/MiniMax-H3-Image","video":"MiniMaxAI/MiniMax-H3"}
DATA = Path(os.environ.get("DATA_DIR","/root/autodl-tmp/ai-generation")).resolve()
MAX_UPLOAD = 30*1024*1024
def args():
    p=argparse.ArgumentParser()
    p.add_argument("--model",choices=["image","video","both"],default="both")
    p.add_argument("--video-variant",choices=["fl2va","ref2va","fl2va+ref2va"],default="fl2va")
    p.add_argument("--profile",choices=["auto","quality","balanced","economy"],default="auto")
    p.add_argument("--num-gpus",type=int,default=1)
    p.add_argument("--port",type=int,default=6006)
    p.add_argument("--source",choices=["auto","huggingface"],default="auto")
    p.add_argument("--download-only",action="store_true")
    p.add_argument("--lazy-download",action="store_true")
    p.add_argument("--comfy-dir",default=os.getenv("COMFY_DIR","/root/ComfyUI"))
    p.add_argument("--comfy-port",type=int,default=8188)
    p.add_argument("--comfy-input-dir")
    p.add_argument("--skip-download",action="store_true")
    p.add_argument("--comfy-url",help="Reuse local running ComfyUI, e.g. http://127.0.0.1:8188")
    p.add_argument("--startup-timeout",type=int,default=3600)
    p.add_argument("--task-timeout",type=int,default=7200)
    p.add_argument("--dry-run",action="store_true")
    return p.parse_args()

def upload_path(key):
    if not re.fullmatch(r"[0-9a-f]{32}\.(png|jpg|webp|mp4|wav|mp3)",key):
        raise ValueError("Invalid upload ID")
    p=DATA/"uploads"/key
    if not p.is_file(): raise ValueError("Upload not found")
    return p

def build_image(body):
    prompt=body.get("prompt")
    if not isinstance(prompt,str) or not prompt.strip(): raise ValueError("prompt required")
    size=body.get("size","2048x2048")
    if not isinstance(size,str) or not re.fullmatch(r"\d{2,4}x\d{2,4}",size): raise ValueError("size must be WxH")
    dimensions(size)
    params={"model":MODELS["image"],"prompt":prompt,"size":size,"response_format":"b64_json","num_inference_steps":6}
    if "seed" in body: params["seed"]=int(body["seed"])
    paths=[upload_path(x) for x in body.get("images",[])]
    if len(paths)>8 or any(p.suffix not in (".png",".jpg",".webp") for p in paths): raise ValueError("Invalid image references")
    return params,paths

def build_video(body,variant):
    prompt=body.get("prompt")
    if not isinstance(prompt,str) or not prompt.strip(): raise ValueError("prompt required")
    seconds=int(body.get("seconds",5))
    if not 4<=seconds<=15: raise ValueError("seconds must be 4–15")
    conditions=[]
    for k,index in (("first_frame",0),("last_frame",-1)):
        if k in body:
            p=upload_path(body[k])
            if p.suffix not in (".png",".jpg",".webp"): raise ValueError("Keyframe must be an image")
            conditions.append({"type":"image","uri":p.as_uri(),"role":"keyframe","frame_index":index})
    for key in body.get("references",[]):
        p=upload_path(key)
        kind={".png":"image",".jpg":"image",".webp":"image",".mp4":"video",".wav":"audio",".mp3":"audio"}[p.suffix]
        conditions.append({"type":kind,"uri":p.as_uri(),"role":"reference"})
    task="ref2va" if body.get("references") else ("fl2va" if conditions else "t2va")
    if (task=="ref2va" and "ref2va" not in variant) or (task!="ref2va" and "fl2va" not in variant):
        raise ValueError("Requested task requires another --video-variant")
    if body.get("references") and ("first_frame" in body or "last_frame" in body):
        raise ValueError("Native ComfyUI reference workflow does not yet support mixed keyframes")
    if len(body.get("references",[]))>9: raise ValueError("Too many references")
    ratio=body.get("aspect_ratio","16:9")
    if ratio not in ("auto","16:9","9:16","1:1","4:3","3:4","21:9"): raise ValueError("Unsupported aspect ratio")
    req={"model":MODELS["video"],"prompt":prompt,"seconds":seconds,"task":task,"conditions":conditions,
         "target":{"short_edge":int(body.get("short_edge",768)),"aspect_ratio":ratio,"duration_seconds":float(seconds)},
         "num_outputs_per_prompt":1,"num_inference_steps":20}
    for k in ("seed","num_inference_steps"):
        if k in body: req[k]=int(body[k])
    if not 1<=req["num_inference_steps"]<=100: raise ValueError("Invalid steps")
    if req["target"]["short_edge"] not in (480,576,640,768): raise ValueError("Invalid short_edge")
    if any(sum(c["type"]==typ and c["role"]=="reference" for c in conditions)>limit for typ,limit in (("image",9),("video",3),("audio",3))):
        raise ValueError("Too many references of one type")
    return req

class Manager:
    def __init__(self,a,kinds,gpus,weights=None):
        self.a,self.kinds,self.gpus=a,kinds,gpus
        self.jobs={}
        self.queue=queue.Queue(maxsize=64)
        self.lock=threading.Lock()
        self.active=None
        self.proc=None
        self.ready=False
        self.log=None
        self.weights=weights or {}
        self.comfy=None
    def stop(self):
        self.ready=False
        if self.proc:
            try: os.killpg(self.proc.pid,signal.SIGTERM)
            except ProcessLookupError: pass
            try: self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid,signal.SIGKILL); self.proc.wait()
        self.proc=None
        if self.log: self.log.close(); self.log=None
        self.active=None
    def load(self,kind):
        # One ComfyUI process for both models; ComfyUI handles weight offloading.
        if not self.ready: raise RuntimeError("ComfyUI unavailable")
        self.active=kind
    def connect(self):
        root=Path(self.a.comfy_dir).resolve()
        inp=Path(self.a.comfy_input_dir or root/"input").resolve()
        url=self.a.comfy_url or f"http://127.0.0.1:{self.a.comfy_port}"
        from urllib.parse import urlsplit
        parsed=urlsplit(url)
        if parsed.scheme!="http" or parsed.hostname not in ("127.0.0.1","localhost","::1") or parsed.path not in ("","/") or parsed.username:
            raise ValueError("Only local ComfyUI HTTP URL is supported")
        self.comfy=Comfy(url,inp,self.a.task_timeout)
        try:
            info=self.comfy.json("/object_info")
            print("Reusing running ComfyUI",url,flush=True)
        except Exception:
            if self.a.comfy_url: raise RuntimeError("Specified ComfyUI service unreachable")
            cmd=[os.environ.get("COMFY_PYTHON",sys.executable),str(root/"main.py"),
                 "--listen","127.0.0.1","--port",str(self.a.comfy_port),"--input-directory",str(inp)]
            if self.a.profile=="economy" or min((g.free_gib for g in self.gpus),default=24)<40: cmd+=["--lowvram"]
            if self.a.num_gpus!=1: raise ValueError("ComfyUI native H3 uses one GPU per process")
            self.log=(DATA/"logs"/"comfyui.log").open("ab")
            self.proc=subprocess.Popen(cmd,cwd=root,stdout=self.log,stderr=subprocess.STDOUT,start_new_session=True)
            until=time.monotonic()+self.a.startup_timeout
            while time.monotonic()<until:
                if self.proc.poll() is not None: raise RuntimeError("ComfyUI exited; see logs/comfyui.log")
                try:
                    info=self.comfy.json("/object_info"); break
                except Exception: time.sleep(2)
            else: raise TimeoutError("ComfyUI startup timeout")
        needed={"UNETLoader","CLIPLoader","VAELoader"}
        if "image" in self.kinds: needed.update(["MiniMaxH3ImageConditioning","KSampler","SaveImage"])
        if "video" in self.kinds:
            needed.update(["CreateVideo","SaveVideo","VAEDecodeAudio","SamplerCustomAdvanced"])
            if "fl2va" in self.a.video_variant: needed.add("MiniMaxH3ImageToVideo")
            if "ref2va" in self.a.video_variant: needed.add("MiniMaxH3ReferenceToVideo")
        missing=needed-set(info)
        if missing: raise RuntimeError("ComfyUI missing native H3 nodes: "+", ".join(sorted(missing))+"; update ComfyUI")
        for cls,field,keys in [("UNETLoader","unet_name",("image","fl2va","ref2va")),("CLIPLoader","clip_name",("encoder",)),("VAELoader","vae_name",("image_vae","video_vae","audio_vae"))]:
            entry=info[cls]["input"]["required"][field][0]
            if isinstance(entry,list):
                for key in keys:
                    if key in self.weights and self.weights[key] not in entry: raise RuntimeError(f"ComfyUI cannot see {self.weights[key]}; check models path and restart")
        self.ready=True
    def submit(self,kind,body):
        if kind not in self.kinds: raise ValueError("Model not deployed")
        payload=build_image(body) if kind=="image" else build_video(body,self.a.video_variant)
        key=uuid.uuid4().hex
        with self.lock:
            self.jobs[key]={"id":key,"status":"queued","model":kind}
            try: self.queue.put_nowait((key,kind,payload))
            except queue.Full:
                del self.jobs[key]; raise ValueError("Queue full")
        return key
    def update(self,key,**changes):
        with self.lock: self.jobs[key].update(changes)
    def worker(self):
        while True:
            key,kind,payload=self.queue.get()
            try:
                self.update(key,status="loading")
                self.load(kind)
                self.update(key,status="running")
                self.generate(key,kind,payload)
                self.update(key,status="completed",result=f"/api/task/{key}/content")
            except Exception as e:
                detail=str(e)
                if isinstance(e,HTTPError): detail+=" "+e.read(2048).decode(errors="replace")
                self.update(key,status="failed",error=detail)
            finally: self.queue.task_done()
    def generate(self,key,kind,payload):
        if kind=="image":
            params,paths=payload
            graph=image_graph(params,self.weights,[self.comfy.stage(p) for p in paths],"h3_gateway/"+key)
        else:
            from urllib.parse import urlsplit,unquote
            conditions=[]
            for c in payload["conditions"]:
                p=Path(unquote(urlsplit(c["uri"]).path))
                conditions.append((c,self.comfy.stage(p)))
            graph=video_graph(payload,self.weights,conditions,"h3_gateway/"+key)
        dest=DATA/"outputs"/(key+(".png" if kind=="image" else ".mp4"))
        self.comfy.run(graph,kind,dest)

def handler(manager):
    token=os.getenv("API_TOKEN","")
    class Handler(BaseHTTPRequestHandler):
        def send_json(self,obj,status=200):
            data=json.dumps(obj,ensure_ascii=False).encode()
            self.send_response(status); self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(data))); self.end_headers(); self.wfile.write(data)
        def authorize(self):
            if token and not secrets.compare_digest(self.headers.get("Authorization",""),"Bearer "+token):
                self.send_json({"error":"Unauthorized"},401); return False
            return True
        def body(self,limit):
            n=int(self.headers.get("Content-Length","0"))
            if n<1 or n>limit: raise ValueError("Invalid body size")
            return self.rfile.read(n)
        def do_POST(self):
            if not self.authorize(): return
            try:
                if self.path=="/api/upload":
                    ext=self.headers.get("X-File-Ext","").lower()
                    if ext not in (".png",".jpg",".webp",".mp4",".wav",".mp3"): raise ValueError("Unsupported extension")
                    key=uuid.uuid4().hex+ext
                    (DATA/"uploads"/key).write_bytes(self.body(MAX_UPLOAD))
                    self.send_json({"id":key},201); return
                routes={"/api/image/generate":"image","/api/image/edit":"image","/api/video/generate":"video"}
                if self.path not in routes: self.send_json({"error":"Not found"},404); return
                obj=json.loads(self.body(2*1024*1024))
                if not isinstance(obj,dict): raise ValueError("Expected JSON object")
                if self.path=="/api/image/edit" and not obj.get("images"): raise ValueError("images required")
                key=manager.submit(routes[self.path],obj)
                self.send_json({"id":key,"status":"queued"},202)
            except (ValueError,TypeError,KeyError) as e: self.send_json({"error":str(e)},400)
        def do_GET(self):
            if not self.authorize(): return
            if self.path=="/health":
                self.send_json({"status":"ok","active":manager.active,"backend_ready":manager.ready,"models":manager.kinds}); return
            if self.path=="/api/models":
                self.send_json({"models":manager.kinds,"video_variant":manager.a.video_variant}); return
            if self.path=="/api/gpu/status":
                try: self.send_json({"gpus":[g.__dict__ for g in detect()]})
                except Exception as e: self.send_json({"error":str(e)},503)
                return
            match=re.fullmatch(r"/api/task/([a-f0-9]{32})(/content)?",self.path)
            if not match: self.send_json({"error":"Not found"},404); return
            key,content=match.groups()
            with manager.lock: obj=manager.jobs.get(key,{}).copy()
            if not obj: self.send_json({"error":"Unknown task"},404); return
            if not content: self.send_json(obj); return
            if obj["status"]!="completed": self.send_json({"error":"Not complete"},409); return
            p=DATA/"outputs"/(key+(".png" if obj["model"]=="image" else ".mp4"))
            self.send_response(200); self.send_header("Content-Type","image/png" if obj["model"]=="image" else "video/mp4")
            self.send_header("Content-Length",str(p.stat().st_size)); self.end_headers()
            with p.open("rb") as f: shutil.copyfileobj(f,self.wfile)
    return Handler

def main():
    a=args()
    kinds=["image","video"] if a.model=="both" else [a.model]
    if a.num_gpus!=1: raise SystemExit("Native ComfyUI H3 currently uses a single GPU per process. Select one GPU with CUDA_VISIBLE_DEVICES.")
    for sub in ("uploads","outputs","logs","hf"): (DATA/sub).mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("HF_HOME",str(DATA/"hf"))
    root=Path(a.comfy_dir).resolve(); models=root/"models"
    if not (root/"main.py").is_file(): raise SystemExit("Set COMFY_DIR to an existing ComfyUI installation, or run bootstrap.sh")
    gpus=[] if a.download_only else detect()
    free=min((g.free_gib for g in gpus),default=0)
    profile=choose_profile(models,kinds,a.video_variant,a.profile,free)
    manifest=prefer_existing(models,plan(kinds,a.video_variant,profile),a.profile)
    print("ComfyUI profile:",profile,"weights:",manifest,"free disk GiB:",round(shutil.disk_usage(DATA).free/2**30,1),flush=True)
    if a.dry_run: return
    if a.lazy_download: raise SystemExit("ComfyUI requires weights before inference; use --skip-download for preinstalled weights")
    weights=prepare(models,manifest,not a.skip_download)
    if a.download_only: return
    if not gpus or free<12: raise SystemExit("Insufficient available GPU memory (or missing GPU)")
    manager=Manager(a,kinds,gpus,weights)
    try:
        manager.connect()
        threading.Thread(target=manager.worker,daemon=True).start()
        server=ThreadingHTTPServer(("127.0.0.1",a.port),handler(manager))
        def shutdown(signum,frame): raise KeyboardInterrupt
        signal.signal(signal.SIGTERM,shutdown)
        try:
            print(f"HTTP: http://127.0.0.1:{a.port} ; ComfyUI: {manager.comfy.url}",flush=True)
            server.serve_forever()
        except KeyboardInterrupt: pass
        finally: server.server_close()
    finally: manager.stop()
if __name__=="__main__": main()
