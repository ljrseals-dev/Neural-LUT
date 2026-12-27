#!/usr/bin/env python3
"""Stream FiveK pairs from Hugging Face into pairs.jsonl. Research-use licence; see the dataset card.
pip install datasets pillow numpy"""
import argparse,json
import numpy as np

def sample(before,after,n,rng):
    a,b=before.convert("RGB"),after.convert("RGB")
    if abs(a.width/a.height-b.width/b.height)>0.01: return None   # misaligned pair: skip
    a,b=(i.resize((512,max(1,round(512*a.height/a.width)))) for i in(a,b))
    x,y=(np.asarray(i).reshape(-1,3) for i in(a,b))
    k=rng.choice(len(x),min(n,len(x)),replace=False)
    return np.concatenate([x[k],y[k]],1).ravel().tolist()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images",type=int,default=200); p.add_argument("--expert",default="c",choices=list("abcde"))
    o=p.parse_args()
    from datasets import load_dataset
    rows=load_dataset("logasja/mit-adobe-fivek",o.expert,split="train",streaming=True)
    rng=np.random.default_rng(0); n=skipped=0
    with open("pairs.jsonl","w") as f:
        for row in rows:
            if n>=o.images: break
            s=sample(row["original"],row["augmented"],4096,rng)
            if s is None: skipped+=1; continue
            f.write(json.dumps({"image":n,"pairs":s},separators=(",",":"))+"\n"); n+=1
            if n%10==0: print(n,"images")
    print(f"wrote {n} images, skipped {skipped}")
if __name__=="__main__": main()
