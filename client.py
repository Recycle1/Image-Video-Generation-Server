"""Windows/Linux SDK. No pip install required; run after opening SSH tunnel."""
import argparse, json, os, time
from pathlib import Path
from urllib.request import Request, urlopen

class Client:
    def __init__(self,base="http://127.0.0.1:6006",token=None):
        self.base=base.rstrip("/")
        self.token=token if token is not None else os.getenv("API_TOKEN","")
    def request(self,path,body=None,headers=None):
        headers=dict(headers or {})
        if self.token: headers["Authorization"]="Bearer "+self.token
        if isinstance(body,dict):
            body=json.dumps(body).encode(); headers["Content-Type"]="application/json"
        with urlopen(Request(self.base+path,body,headers),timeout=300) as r: return r.read()
    def json(self,path,body=None): return json.loads(self.request(path,body))
    def upload(self,file):
        p=Path(file); return json.loads(self.request("/api/upload",p.read_bytes(),
            {"X-File-Ext":p.suffix.lower(),"Content-Type":"application/octet-stream"}))["id"]
    def image(self,prompt,size="2048x2048",images=(),**kwargs):
        ids=[self.upload(p) for p in images]
        return self.json("/api/image/edit" if ids else "/api/image/generate",dict(prompt=prompt,size=size,images=ids,**kwargs))["id"]
    def video(self,prompt,seconds=5,first_frame=None,last_frame=None,references=(),**kwargs):
        body=dict(prompt=prompt,seconds=seconds,**kwargs)
        for name,path in (("first_frame",first_frame),("last_frame",last_frame)):
            if path: body[name]=self.upload(path)
        if references: body["references"]=[self.upload(p) for p in references]
        return self.json("/api/video/generate",body)["id"]
    def wait(self,key,output,timeout=14400):
        until=time.monotonic()+timeout
        while time.monotonic()<until:
            obj=self.json("/api/task/"+key); print(obj["status"],flush=True)
            if obj["status"]=="failed": raise RuntimeError(obj.get("error"))
            if obj["status"]=="completed":
                dest=Path(output); dest.parent.mkdir(parents=True,exist_ok=True)
                tmp=dest.with_suffix(dest.suffix+".part")
                tmp.write_bytes(self.request("/api/task/"+key+"/content"))
                tmp.replace(dest); return dest
            time.sleep(3)
        raise TimeoutError(key)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--model",choices=["image","video"],default="image")
    p.add_argument("--prompt",default="A cute original pixel-art game monster, plain white background")
    p.add_argument("--first-frame"); p.add_argument("--last-frame")
    p.add_argument("--reference",action="append",default=[])
    p.add_argument("--size",default="2048x2048"); p.add_argument("--seconds",type=int,default=5)
    p.add_argument("--output")
    a=p.parse_args(); c=Client()
    key=c.image(a.prompt,a.size,a.reference) if a.model=="image" else c.video(a.prompt,a.seconds,a.first_frame,a.last_frame,a.reference)
    print(c.wait(key,a.output or ("output.png" if a.model=="image" else "output.mp4")))
