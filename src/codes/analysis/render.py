"""Regenerate the ranked 100K figure set from saved PNGs and whole-image scores."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
MODELS = ['SwinIR-S', 'PA-SFIR']
METRICS = {'dsl_fiqa':'DSL-FIQA', 'topiq_fr':'TOPIQ-FR'}
# Inspection boxes chosen after ranking. Coordinates are on the 1024-pixel HR grid.
BOXES = {
    '00739':(416,672), '56586':(576,384), '31427':(512,416),
    '24080':(640,224), '44600':(320,384), '32695':(416,672),
    '00061':(256,384), '42706':(544,384), '21686':(544,336),
    '54064':(432,672)}
INK, GREEN, SOFT = '#112d45', '#006c60', '#486479'
N = 192


def ranking():
    with (OUT.parents[1]/'results/rescore_100k/per_image.csv').open() as f:
        scores = {(r['run'], r['image']):r for r in csv.DictReader(f)}
    names = sorted({n for _,n in scores})
    assert len(scores)==500 and len(names)==125
    result=[]
    for scale in [4,8]:
        for metric in METRICS:
            rows=[]
            for n in names:
                a,b=[float(scores[f'x{scale}_100k_{m}',n][metric]) for m in MODELS]
                assert np.isfinite([a,b]).all() and a>0
                rows.append(dict(scale=scale,metric=metric,image=n,swinir_s=a,pa_sfir=b,
                                 difference=b-a,relative_percent=100*(b-a)/a))
            rows.sort(key=lambda r:-r['relative_percent'])
            for j,r in enumerate(rows,1):
                r.update(rank=j,x='',y='',side='')
                if j<=3:
                    x,y=BOXES[Path(r['image']).stem]
                    assert 0<=x<=1024-N and 0<=y<=1024-N
                    r.update(x=x,y=y,side=N)
                result.append(r)
    with (OUT/'rankings.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(result[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(result)
    return result


class Figure:
    def __init__(self,w,h):
        self.w,self.h=w,h
        self.fig=plt.figure(figsize=(w/100,h/100),dpi=100,facecolor='white')

    def text(self,x,y,s,size=16,color=INK,bold=False,align='center'):
        self.fig.text(x/self.w,1-y/self.h,s,ha=align,va='center',fontsize=size,
                      color=color,weight='bold' if bold else 'normal')

    def rect(self,x,y,w,h,color):
        self.fig.add_artist(Rectangle((x/self.w,1-(y+h)/self.h),w/self.w,h/self.h,
                                      facecolor=color,edgecolor='none',zorder=-1))

    def image(self,x,y,side,a,box=None):
        ax=self.fig.add_axes([x/self.w,1-(y+side)/self.h,side/self.w,side/self.h])
        ax.imshow(a,interpolation='nearest' if len(a)<=side else 'lanczos')
        ax.set_axis_off()
        if box:
            bx,by=box
            f=len(a)/1024
            for color,lw in [('white',4),('#dc303b',2.3)]:
                ax.add_patch(Rectangle((bx*f-.5,by*f-.5),N*f,N*f,fill=False,edgecolor=color,lw=lw))

    def save(self,path):
        self.fig.savefig(path,dpi=100)
        plt.close(self.fig)


def load(r,source):
    name,s=r['image'],r['scale']
    lr=Image.open(source/f'dataset/ffhq_lightweight_x{s}/test'/name).convert('RGB')
    bicubic=lr.resize((1024,1024),Image.Resampling.BICUBIC)
    sr=[]
    for model, label in [('baseline', 'SwinIR-S'), ('pa', 'PA-SFIR')]:
        path = source/'runs'/f'pasfir_x{s}_{label}_100000steps/test/sr'/name
        if not path.exists():
            path,=(source/'runs').glob(f'*native_bicubic_100k*native_x{s}_{model}*100000steps/test/sr/{name}')
        sr.append(Image.open(path).convert('RGB'))
    hr=Image.open(source/'dataset/ffhq_1024/test'/name).convert('RGB')
    assert all(im.size==(1024,1024) for im in [*sr,hr]) and lr.size==(1024//s,)*2
    return [np.asarray(im) for im in (lr,bicubic,*sr,hr)]


def zoom(im,r):
    x,y=r['x'],r['y']
    return im[y:y+N,x:x+N]


def gallery(rows,source,path):
    w=1560
    f=Figure(w,114+len(rows)*376+58)
    for i,t in enumerate(['LR + region','Bicubic','SwinIR-S','PA-SFIR','HR reference']):
        f.text(172+i*304,56,t,23,GREEN if i==3 else INK,True)
    for j,r in enumerate(rows):
        top=100+376*j
        if j:f.rect(28,top-14,w-56,2,'#dbe4ea')
        for i,a in enumerate(load(r,source)):
            x=28+i*304
            f.image(x,top,288,a if not i else zoom(a,r),(r['x'],r['y']) if not i else None)
        f.text(172,top+322,f"×{r['scale']}   {METRICS[r['metric']]}",18,INK,True)
        f.text(476,top+322,f"Rank {r['rank']} / 125",16,SOFT)
        f.text(780,top+322,f"{r['swinir_s']:.6f}",18,INK,True)
        f.rect(940,top+298,288,50,'#e4f5ef')
        f.text(1084,top+322,f"{r['pa_sfir']:.6f}  (+{r['relative_percent']:.2f}%)",16,GREEN,True)
        f.text(1388,top+322,r['image'],16,SOFT)
    f.text(w/2,f.h-46,'100K EMA     /     Whole-image scores     /     Relative gain vs. SwinIR-S     /     192 × 192 detail',17,SOFT)
    f.save(path)


def slide(r,source,scores):
    f=Figure(1920,1080)
    data=load(r,source)
    mid=METRICS[r['metric']]
    f.text(44,54,f"×{r['scale']}   /   Largest relative {mid} gain",26,INK,True,'left')
    f.text(1874,54,f"FFHQ   {r['image']}     •     100K EMA",19,SOFT,True,'right')
    f.rect(44,95,1832,2,'#dbe4ea')
    for i,(title,a) in enumerate(zip(['Bicubic','SwinIR-S','PA-SFIR','HR reference'],data[1:])):
        x=44+406*i
        f.text(x+192,139,title,20,GREEN if i==2 else INK,True)
        f.image(x,174,384,a,(r['x'],r['y']))
        f.image(x,588,384,zoom(a,r))
    f.text(1773,139,'Whole image',17,SOFT,True)
    for i,(k,label) in enumerate(METRICS.items()):
        y=174+414*i
        f.rect(1666,y,211,384,'#e4f5ef' if k==r['metric'] else '#f2f6f9')
        a,b=[float(scores[f"x{r['scale']}_100k_{m}",r['image']][k]) for m in MODELS]
        f.text(1771,y+48,label,18,INK,True)
        f.text(1771,y+112,f'{100*(b-a)/a:+.2f}%',27,GREEN if b>a else INK,True)
        for j,(model,n) in enumerate(zip(MODELS,[a,b])):
            f.text(1771,y+190+j*92,model,15,SOFT)
            f.text(1771,y+227+j*92,f'{n:.6f}',18,INK,True)
    f.text(44,1026,f"Matched 192 × 192 crop at ({r['x']}, {r['y']})     /     2× display",17,SOFT,False,'left')
    f.text(1875,1026,'Rank 1 of 125 for '+mid+'    /    Percent change vs. SwinIR-S',17,SOFT,False,'right')
    f.save(OUT/f"x{r['scale']}_{r['metric']}.png")


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=ROOT)
    source=parser.parse_args().source
    rows=ranking()
    with (OUT.parents[1]/'results/rescore_100k/per_image.csv').open() as f:
        scores={(r['run'],r['image']):r for r in csv.DictReader(f)}
    best=[r for r in rows if r['rank']==1]
    gallery(best,source,OUT/'ranked.png')
    for s in [4,8]:
        gallery([r for r in rows if r['scale']==s and r['rank']<=3],source,OUT/f'x{s}_gallery.png')
    for r in best:slide(r,source,scores)
