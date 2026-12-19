"""AutoDL deploy launcher + local-only HTTP task gateway."""
import argparse, base64, json, os, queue, re, secrets, shutil, signal, socket, subprocess, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from profiles import detect, flags

MODELS = {"image":"MiniMaxAI/MiniMax-H3-Image","video":"MiniMaxAI/MiniMax-H3"}
DATA = Path(os.environ.get("DATA_DIR","/root/autodl-tmp/ai-generation")).resolve()
MAX_UPLOAD = 30*1024*1024
def args():
    p=argparse.ArgumentParser()
    p.add_argument("--model",choices=["image","video","both"],default="both")
    p.add_argument("--video-variant",choices=["fl2va","ref2va","fl2va+ref2va"],default="fl2va")
    p.add_argument("--profile",choices=["quality","balanced","economy"],default="quality")
    p.add_argument("--num-gpus",type=int,default=1)
    p.add_argument("--port",type=int,default=6006)
    p.add_argument("--source",choices=["auto","huggingface","modelscope"],default="auto")
    p.add_argument("--load-mode",choices=["auto","on-demand","resident"],default="auto")
    p.add_argument("--download-only",action="store_true")
    p.add_argument("--lazy-download",action="store_true")
    p.add_argument("--image-path")
    p.add_argument("--video-path")
    p.add_argument("--startup-timeout",type=int,default=3600)
    p.add_argument("--task-timeout",type=int,default=7200)
    p.add_argument("--dry-run",action="store_true")
    return p.parse_args()

def download(a, kinds):
    from huggingface_hub import snapshot_download
    if a.source=="modelscope" and "image" in kinds and not a.image_path:
        raise RuntimeError("Image ModelScope mapping not verified; use Hugging Face or --image-path")
    if "video" in kinds and not a.video_path:
        patterns=["model_index.json","text_encoder/*"]
        if "fl2va" in a.video_variant: patterns.append("FL2VA/*")
        if "ref2va" in a.video_variant: patterns.append("Ref2VA/*")
        if a.source=="modelscope":
            from modelscope import snapshot_download as ms
            a.video_path=ms("MiniMax/MiniMax-H3",allow_patterns=patterns)
        else:
            snapshot_download(MODELS["video"],allow_patterns=patterns)
    if "image" in kinds and not a.image_path:
        snapshot_download(MODELS["image"],allow_patterns=["model_index.json","pdd_config.json",
            "pdd_fused_heads.safetensors","processor/*","tokenizer/*","transformer/*","vae/*","scheduler/*"])
        snapshot_download(MODELS["video"],allow_patterns=["text_encoder/*","model_index.json"])

def http(url, body=None, headers=None, timeout=60):
    if isinstance(body,dict):
        body=json.dumps(body).encode()
        headers={"Content-Type":"application/json",**(headers or {})}
    with urlopen(Request(url,data=body,headers=headers or {}),timeout=timeout) as r:
        return r.read()

def backend_json(url, body=None, timeout=60):
    return json.loads(http(url,body,timeout=timeout))

def multipart(fields, paths):
    boundary=uuid.uuid4().hex
    chunks=[]
    for k,v in fields.items():
        chunks.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
    for p in paths:
        chunks.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{p.name}\"\r\nContent-Type: application/octet-stream\r\n\r\n".encode()+p.read_bytes()+b"\r\n")
    return b"".join(chunks)+f"--{boundary}--\r\n".encode(), {"Content-Type":"multipart/form-data; boundary="+boundary}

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
    w,h=map(int,size.split("x"))
    if max(w,h)>8192 or w*h>16777216 or min(w,h)<32: raise ValueError("Unsupported image size")
    params={"model":MODELS["image"],"prompt":prompt,"size":size,"response_format":"b64_json","num_inference_steps":6}
    for k in ("seed","quality","min_generation_area"):
        if k in body: params[k]=body[k]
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
    ratio=body.get("aspect_ratio","auto" if conditions else "16:9")
    if ratio not in ("auto","16:9","9:16","1:1","4:3","3:4","21:9"): raise ValueError("Unsupported aspect ratio")
    req={"model":MODELS["video"],"prompt":prompt,"seconds":seconds,"task":task,"conditions":conditions,
         "target":{"short_edge":768,"aspect_ratio":ratio,"duration_seconds":float(seconds)},
         "num_outputs_per_prompt":1,"num_inference_steps":50,"flow_shift":12.0,"audio_flow_shift":3.0}
    for k in ("seed","quality","num_inference_steps","flow_shift","audio_flow_shift"):
        if k in body: req[k]=body[k]
    return req

class Manager:
    def __init__(self,a,kinds,gpus):
        self.a,self.kinds,self.gpus=a,kinds,gpus
        self.jobs={}
        self.queue=queue.Queue(maxsize=64)
        self.lock=threading.Lock()
        self.active=None
        self.proc=None
        self.ready=False
        self.port=None
        self.log=None
    def command(self,kind,port):
        path=getattr(self.a,kind+"_path") or MODELS[kind]
        # use the public CLI rather than an internal module
        cmd=[shutil.which("sglang") or "sglang","serve","--model-path",path,
             "--model-type","diffusion","--served-model-name",MODELS[kind],"--host","127.0.0.1","--port",str(port)]
        if kind=="video": cmd += ["--model-variant",self.a.video_variant]
        if getattr(self.a,kind+"_path"): cmd += ["--model-id",MODELS[kind]]
        return cmd+flags(kind,self.gpus,self.a.profile,self.a.num_gpus)
    @property
    def url(self): return f"http://127.0.0.1:{self.port}"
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
        if kind==self.active and self.proc and self.proc.poll() is None and self.ready: return
        self.stop()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0)); self.port=sock.getsockname()[1]
        cmd=self.command(kind,self.port)
        print("启动:",cmd,flush=True)
        self.log=(DATA/"logs"/f"{kind}.log").open("ab")
        env=os.environ.copy()
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF","expandable_segments:True")
        self.proc=subprocess.Popen(cmd,stdout=self.log,stderr=subprocess.STDOUT,start_new_session=True,env=env,cwd=DATA)
        self.active=kind
        until=time.monotonic()+self.a.startup_timeout
        while time.monotonic()<until:
            if self.proc.poll() is not None: break
            try:
                http(self.url+"/health",timeout=5); self.ready=True; return
            except Exception: time.sleep(3)
        self.stop()
        raise RuntimeError(f"{kind} backend failed to become ready; see {DATA}/logs/{kind}.log")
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
                self.stop()
                self.update(key,status="failed",error=detail)
            finally: self.queue.task_done()
    def generate(self,key,kind,payload):
        timeout=self.a.task_timeout
        if kind=="image":
            params,paths=payload
            if paths:
                body,headers=multipart(params,paths)
                obj=json.loads(http(self.url+"/v1/images/edits",body,headers,timeout))
            else:
                obj=backend_json(self.url+"/v1/images/generations",params,timeout)
            data=base64.b64decode(obj["data"][0]["b64_json"],validate=True)
            suffix=".png"
        else:
            obj=backend_json(self.url+"/v1/videos",payload,60)
            remote=obj["id"]
            until=time.monotonic()+timeout
            while True:
                if time.monotonic()>until: raise TimeoutError("Video generation timed out")
                obj=backend_json(self.url+"/v1/videos/"+remote)
                if obj["status"]=="completed": break
                if obj["status"] in ("failed","cancelled"): raise RuntimeError(str(obj))
                time.sleep(3)
            data=http(self.url+"/v1/videos/"+remote+"/content",timeout=timeout)
            suffix=".mp4"
        dest=DATA/"outputs"/(key+suffix)
        tmp=dest.with_suffix(".tmp"); tmp.write_bytes(data); tmp.rename(dest)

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
    if a.model=="both" and a.load_mode=="resident":
        raise SystemExit("Both uses safe sequential model switching; dual residency not implemented")
    if a.source=="modelscope" and "image" in kinds and not a.image_path:
        raise SystemExit("ModelScope image mapping unverified; use huggingface or local --image-path")
    for sub in ("uploads","outputs","logs","hf"): (DATA/sub).mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("HF_HOME",str(DATA/"hf"))
    print("Data disk free GiB:",round(shutil.disk_usage(DATA).free/2**30,1),flush=True)
    if a.download_only:
        download(a,kinds); return
    gpus=detect()
    manager=Manager(a,kinds,gpus)
    for kind in kinds: print("计划:",manager.command(kind,30010),flush=True)
    if a.dry_run: return
    if not a.lazy_download: download(a,kinds)
    elif a.source=="modelscope":
        raise SystemExit("Use predownload with ModelScope")
    if a.load_mode=="resident" or (len(kinds)==1 and a.load_mode=="auto"): manager.load(kinds[0])
    threading.Thread(target=manager.worker,daemon=True).start()
    server=ThreadingHTTPServer(("127.0.0.1",a.port),handler(manager))
    def shutdown(signum,frame): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,shutdown)
    try:
        print(f"HTTP: http://127.0.0.1:{a.port} (SSH tunnel)",flush=True)
        server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close(); manager.stop()
if __name__=="__main__": main()
