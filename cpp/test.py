import json,subprocess
import numpy as np
from PIL import Image
import fetch
r=np.random.default_rng(1)
with open("t.jsonl","w") as f:
    for i in range(30):
        x=r.integers(0,256,(32,32,3)); y=(np.clip((x/255)**[0.8,1.0,1.3]*[1,0.95,0.85],0,1)*255).round().astype(int)
        s=np.concatenate([x.reshape(-1,3),y.reshape(-1,3)],1).ravel().tolist()
        f.write(json.dumps({"image":i,"pairs":s},separators=(",",":"))+"\n")
im=Image.new("RGB",(64,48),(10,20,30)); assert len(fetch.sample(im,im,100,r))==600
assert fetch.sample(im,Image.new("RGB",(48,64)),10,r) is None
out=subprocess.run(["./lut_train","t.jsonl","t.cube"],capture_output=True,text=True,check=True).stdout; print(out.strip())
w=out.split(); assert float(w[w.index("held-out")+2])<float(w[w.index("no-change")+2])/4
open("bad.jsonl","w").write('{"image":0,"pairs":[1,2,999,4,5,6]}\n')
assert subprocess.run(["./lut_train","bad.jsonl","b.cube"],capture_output=True).returncode==1
print("tests passed")
