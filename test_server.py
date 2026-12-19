import unittest,tempfile,threading,json,base64
from pathlib import Path
from unittest.mock import patch
import start
from profiles import GPU,flags
from types import SimpleNamespace
from client import Client
class Test(unittest.TestCase):
    def test_profiles(self):
        for name in ("image","video"):
            self.assertIn("--num-gpus",flags(name,[GPU("4090",23,24)]))
            self.assertIn("--ulysses-degree",flags(name,[GPU("H200",138,141)]*2,count=2))
        self.assertRaises(ValueError,flags,"video",[GPU("10GB",9,10)])
    def test_video(self):
        self.assertEqual(start.build_video({"prompt":"test"},"fl2va")["task"],"t2va")
        self.assertRaises(ValueError,start.build_video,{"prompt":"test","seconds":3},"fl2va")
    def test_http(self):
        with tempfile.TemporaryDirectory() as td, patch.object(start,"DATA",Path(td)):
            for d in ("outputs","uploads","logs"): (Path(td)/d).mkdir()
            a=SimpleNamespace(video_variant="fl2va")
            m=start.Manager(a,["image","video"],[])
            # Fake model execution, exercise actual HTTP queue/upload/status/download.
            def run(key,kind,payload):
                (Path(td)/"outputs"/(key+(".png" if kind=="image" else ".mp4"))).write_bytes(b"test-result")
            with patch.object(m,"load"), patch.object(m,"generate",side_effect=run):
                threading.Thread(target=m.worker,daemon=True).start()
                h=start.ThreadingHTTPServer(("127.0.0.1",0),start.handler(m))
                t=threading.Thread(target=h.serve_forever,daemon=True); t.start()
                try:
                    c=Client("http://127.0.0.1:"+str(h.server_port),token="")
                    self.assertEqual(c.json("/health")["status"],"ok")
                    f=Path(td)/"ref.png"; f.write_bytes(b"reference")
                    key=c.video("move",first_frame=f)
                    m.queue.join()
                    self.assertEqual(c.json("/api/task/"+key)["status"],"completed")
                    self.assertEqual(c.request("/api/task/"+key+"/content"),b"test-result")
                    key=c.image("sprite",images=[f]); m.queue.join()
                    self.assertEqual(c.json("/api/task/"+key)["status"],"completed")
                finally: h.shutdown(); h.server_close()
if __name__=="__main__": unittest.main()
