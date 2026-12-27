import pathlib,shutil,subprocess,tempfile
import numpy as np
from PIL import Image
import neural_lut as N
d=pathlib.Path(tempfile.mkdtemp()); (d/"b").mkdir(); (d/"a").mkdir(); r=np.random.default_rng(1)
for i in range(3):
    x=r.integers(0,256,(64,64,3)).astype(np.float32)/255
    y=np.clip(x**[0.8,1.0,1.3]*[1.0,0.95,0.85]+[0.03,0,0.02],0,1)
    for folder,img in(("b",x),("a",y)): Image.fromarray((img*255).round().astype(np.uint8)).save(d/folder/f"{i}.png")
err,base=N.train(d/"b",d/"a",d/"look.cube"); assert err<base/4,(err,base)
assert "scale=" not in " ".join(N.command("i","l.cube","o",1))
if shutil.which("ffmpeg"):   # ffmpeg must read the file the same way we do
    subprocess.run(["ffmpeg","-y","-loglevel","error","-i",d/"b/2.png","-vf",f"lut3d=file={d}/look.cube",d/"out.png"],check=True)
    diff=np.abs(np.asarray(Image.open(d/"out.png").convert("RGB"),float)-np.asarray(Image.open(d/"a/2.png"),float)).mean()/255
    assert diff<base/4,diff; print("ffmpeg check passed")
    subprocess.run(["ffmpeg","-loglevel","error","-f","lavfi","-i","testsrc=s=320x240:d=1",d/"in.mp4"],check=True)
    subprocess.run(N.command(str(d/"in.mp4"),str(d/"look.cube"),str(d/"out.mp4"),2),check=True,capture_output=True)
    print("video desqueeze check passed")
else: print("ffmpeg not installed: video checks not run")
print("tests passed")
