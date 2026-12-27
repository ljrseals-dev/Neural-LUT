#!/usr/bin/env python3
"""train BEFORE_DIR AFTER_DIR OUT.cube | video IN LUT OUT [--desqueeze 2]"""
import argparse,pathlib,subprocess,sys
import numpy as np
from PIL import Image

def pairs(before,after):
    out=[]
    for a in sorted(pathlib.Path(before).iterdir()):
        b=pathlib.Path(after)/a.name
        if not b.is_file(): raise SystemExit(f"no graded frame for {a.name}")
        x,y=(np.asarray(Image.open(p).convert("RGB"),np.float32)/255 for p in(a,b))
        if x.shape!=y.shape: raise SystemExit(f"size differs: {a.name}")
        out.append((x.reshape(-1,3),y.reshape(-1,3)))
    if len(out)<2: raise SystemExit("need at least 2 pairs: one is held out")
    return out

def forward(w,x):
    h=[x*2-1]
    for i in range(0,len(w)-2,2): h.append(np.tanh(h[-1]@w[i]+w[i+1]))
    return x+h[-1]@w[-2]+w[-1],h          # learns the change from the input colour

def fit(x,y,steps=3000,seed=0):
    r=np.random.default_rng(seed); w=[]
    for a,b in((3,32),(32,32),(32,3)):
        w+=[r.normal(0,a**-.5,(a,b)).astype(np.float32),np.zeros(b,np.float32)]
    w[-2]*=0                              # start as "no change"
    m=[0*p for p in w]; v=[0*p for p in w]
    for t in range(1,steps+1):
        i=r.integers(0,len(x),1024); pred,h=forward(w,x[i])
        d=2*(pred-y[i])/pred.size; g=[None]*len(w)
        for k in(2,1,0):
            g[2*k]=h[k].T@d; g[2*k+1]=d.sum(0)
            if k: d=(d@w[2*k].T)*(1-h[k]**2)
        lr=.01*(1-.9*t/steps)
        for j in range(len(w)):
            m[j]=.9*m[j]+.1*g[j]; v[j]=.999*v[j]+.001*g[j]**2
            w[j]-=lr*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1e-8)
    return w

def bake(w,n=33):
    v=np.linspace(0,1,n,dtype=np.float32)
    b,g,r=np.meshgrid(v,v,v,indexing="ij")          # .cube order: red changes fastest
    return np.clip(forward(w,np.stack([r,g,b],-1).reshape(-1,3))[0],0,1)

def sample(lut,x,n=33):
    """Trilinear lookup, so the reported error is that of the file, not the network."""
    p=x*(n-1); lo=np.minimum(p.astype(int),n-2); f=p-lo; out=0
    for c in range(8):
        o=np.array([c&1,c>>1&1,c>>2&1]); q=lo+o
        out=out+np.where(o,f,1-f).prod(1,keepdims=True)*lut[q[:,0]+n*q[:,1]+n*n*q[:,2]]
    return out

def train(before,after,cube):
    p=pairs(before,after); x,y=(np.concatenate(z) for z in zip(*p[:-1])); hx,hy=p[-1]
    lut=bake(fit(x,y))
    err=float(np.abs(sample(lut,hx)-hy).mean()); base=float(np.abs(hx-hy).mean())
    pathlib.Path(cube).write_text("LUT_3D_SIZE 33\n"+"".join("%.6f %.6f %.6f\n"%tuple(c) for c in lut))
    print(f"held-out error {err:.4f}   no-change error {base:.4f}")
    return err,base

def command(src,cube,dst,desqueeze):
    if any(c in cube for c in "':,;[]\\"): raise SystemExit("rename the LUT: unsafe characters")
    chain=[f"scale=trunc(iw*{desqueeze}/2)*2:ih","setsar=1"] if desqueeze!=1 else []
    chain.append(f"lut3d=file='{cube}'")
    return ["ffmpeg","-n","-i",src,"-vf",",".join(chain),"-map","0:v:0","-map","0:a?","-c:a","copy",
            "-c:v","libx264","-crf","16","-pix_fmt","yuv420p",dst]

if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__); s=a.add_subparsers(dest="cmd",required=True)
    t=s.add_parser("train"); [t.add_argument(n) for n in("before","after","cube")]
    v=s.add_parser("video"); [v.add_argument(n) for n in("src","cube","dst")]
    v.add_argument("--desqueeze",type=float,default=1.0,choices=[1.0,2.0])
    o=a.parse_args()
    if o.cmd=="train": train(o.before,o.after,o.cube)
    else: sys.exit(subprocess.run(command(o.src,o.cube,o.dst,o.desqueeze)).returncode)
