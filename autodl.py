"""Optional local AutoDL Pro lifecycle CLI. All paid/destructive operations opt-in."""
import argparse, json, os, shlex, subprocess
from urllib.request import Request,urlopen
from pathlib import Path
BASE="https://api.autodl.com/api/v1/dev/instance/pro/"
REPO="https://github.com/Recycle1/Image-Video-Generation-Server.git"
def api(action,body,method="POST"):
    token=os.getenv("AUTODL_TOKEN")
    if not token: raise SystemExit("Set AUTODL_TOKEN locally (never commit it).")
    req=Request(BASE+action,json.dumps(body).encode(),{"Authorization":token,"Content-Type":"application/json"},method=method)
    with urlopen(req,timeout=60) as f: obj=json.load(f)
    if obj.get("code")!="Success": raise RuntimeError(obj.get("msg","AutoDL request failed"))
    return obj.get("data")
def start_command(model,count,variant):
    root="/root/image-video-server"
    command=f"if [ -d {root}/.git ]; then git -C {root} pull --ff-only; else git clone {REPO} {root}; fi && cd {root} && DATA_DIR=/root/ai-generation bash bootstrap.sh --model {model} --num-gpus {count} --video-variant {variant}"
    return command
def main():
    p=argparse.ArgumentParser()
    subs=p.add_subparsers(dest="action",required=True)
    c=subs.add_parser("create")
    c.add_argument("--model",choices=["image","video","both"],default="both")
    c.add_argument("--gpu",default="pro6000-p")
    c.add_argument("--count",type=int,choices=[1],default=1)
    c.add_argument("--image",required=True,help="Compatible official image UUID")
    c.add_argument("--disk",type=int,default=200,help="Extra system disk GiB, billed")
    c.add_argument("--cuda",type=int,default=130)
    c.add_argument("--variant",choices=["fl2va","ref2va","fl2va+ref2va"],default="fl2va")
    c.add_argument("--confirm",action="store_true",help="Actually rent GPU")
    for action in ("status","connect","stop","release"):
        s=subs.add_parser(action); s.add_argument("id")
        if action in ("stop","release"): s.add_argument("--confirm",action="store_true")
    a=p.parse_args()
    if a.action=="create":
        if not 0<=a.disk<=500: p.error("--disk must be 0–500")
        body={"req_gpu_amount":a.count,"expand_system_disk_by_gb":a.disk,"gpu_spec_uuid":a.gpu,
              "image_uuid":a.image,"cuda_v_from":a.cuda,"instance_name":"MiniMax H3 "+a.model,
              "start_command":start_command(a.model,a.count,a.variant)}
        if not a.confirm: print("Dry run, no cost:",json.dumps(body,indent=2)); return
        print("Instance ID:",api("create",body)); return
    body={"instance_uuid":a.id}
    if a.action in ("status","connect"):
        data=api("snapshot",body,"GET")
        if a.action=="status":
            print(json.dumps({k:data.get(k) for k in ("snapshot_gpu_alias_name","usage_info","proxy_host","ssh_port")},indent=2))
        else:
            print("Use AutoDL console SSH password if prompted. Ctrl+C closes tunnel.")
            subprocess.run(["ssh","-N","-o","ExitOnForwardFailure=yes","-L","6006:127.0.0.1:6006","-L","8188:127.0.0.1:8188","-p",str(data["ssh_port"]),"root@"+data["proxy_host"]],check=True)
        return
    if not a.confirm: p.error("Requires --confirm; release deletes the instance. Download all results first.")
    print(api({"stop":"power_off","release":"release"}[a.action],body))
if __name__=="__main__": main()
