import unittest,tempfile,threading,json
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import start
from comfy_backend import plan,build_image,build_video,choose_profile,prefer_existing,Comfy
from client import Client

class Test(unittest.TestCase):
    def test_manifest(self):
        image=plan(["image"],"fl2va","quality")
        both=plan(["image","video"],"fl2va","balanced")
        self.assertNotIn("fl2va",image); self.assertIn("fl2va",both); self.assertNotIn("ref2va",both)
        self.assertEqual(sum(k=="encoder" for k in both),1)
    def test_graph(self):
        w={k:p.split("/")[-1] for k,(_,p) in plan(["image","video"],"fl2va+ref2va","balanced").items()}
        g=build_image({"size":"2048x2048","prompt":"sprite","seed":42},w,["hero.png"],"test")
        self.assertEqual(g["4"]["inputs"]["images.image_0"],["100",0])
        self.assertEqual(g["6"]["inputs"]["steps"],6)
        p=start.build_video({"prompt":"move","seconds":5},"fl2va")
        g=build_video(p,w,[({"role":"keyframe","type":"image","frame_index":0},"hero.png")],"test")
        self.assertEqual(g["5"]["inputs"]["first_frame"],["100",0])
        self.assertEqual(g["5"]["inputs"]["length"],124)
        self.assertEqual(g["14"]["class_type"],"SaveVideo")
    def test_http(self):
        with tempfile.TemporaryDirectory() as td,patch.object(start,"DATA",Path(td)):
            for d in ("outputs","uploads","logs"): (Path(td)/d).mkdir()
            m=start.Manager(SimpleNamespace(video_variant="fl2va"),["image","video"],[])
            def run(key,kind,payload):
                (Path(td)/"outputs"/(key+(".png" if kind=="image" else ".mp4"))).write_bytes(b"test-result")
            with patch.object(m,"load"),patch.object(m,"generate",side_effect=run):
                threading.Thread(target=m.worker,daemon=True).start()
                h=start.ThreadingHTTPServer(("127.0.0.1",0),start.handler(m))
                threading.Thread(target=h.serve_forever,daemon=True).start()
                try:
                    c=Client("http://127.0.0.1:"+str(h.server_port),token="")
                    self.assertEqual(c.json("/health")["status"],"ok")
                    f=Path(td)/"ref.png"; f.write_bytes(b"reference")
                    key=c.video("move",first_frame=f); m.queue.join()
                    self.assertEqual(c.json("/api/task/"+key)["status"],"completed")
                    self.assertEqual(c.request("/api/task/"+key+"/content"),b"test-result")
                    key=c.image("sprite",images=[f]);m.queue.join()
                    self.assertEqual(c.json("/api/task/"+key)["status"],"completed")
                finally: h.shutdown();h.server_close()
    def test_comfy_result(self):
        with tempfile.TemporaryDirectory() as td:
            c=Comfy("http://127.0.0.1:8188",td,20)
            dest=Path(td)/"a.png"
            with patch.object(c,"json",side_effect=[{"prompt_id":"test"},{"test":{"status":{"completed":True},"outputs":{"8":{"images":[{"filename":"a.png","type":"output","subfolder":""}]}}}}]),patch.object(c,"request",return_value=b"png"):
                c.run({},"image",dest)
            self.assertEqual(dest.read_bytes(),b"png")
if __name__=="__main__":unittest.main()
