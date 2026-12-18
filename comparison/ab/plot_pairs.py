"""Matched 1920 x 1080 panels. Render with --dataset and --sr as described in README."""
from pathlib import Path
import csv
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

OUT = Path(__file__).resolve().parent
RUNS = OUT.parents[1]/'reports/rescore_30k'
with (OUT/'ranking.csv').open() as f:
    winners = [r for r in csv.DictReader(f) if int(r['rank']) in (1,125)]
CASES = [(Path(r['image']).stem,r['variant']) for r in winners]
TITLES = {'patch64':'01    Training crop size','no_gain':'02    Spatial gain',
          'no_wavelet':'03    Wavelet processing'}
VS = {'patch64':'Patch 64','no_gain':'No Gain','no_wavelet':'No Wavelet'}
K = ['psnr','ssim','lpips','topiq_fr','pieapp','dsl_fiqa','musiq']
M = ['PSNR ↑','SSIM ↑','LPIPS ↓','TOPIQ-FR ↑','PieAPP ↓','DSL-FIQA ↑','MUSIQ ↑']
INK, TEAL, MUTED, BG = '#112941','#00766d','#486176','#f4f7fa'
W,H = 1920,1080
X = [54,470,886]
SIDE = 1330


def label(x,y,t,size=16,c=INK,b=False,align='left'):
    plt.gcf().text(x/W,1-y/H,t,va='center',ha=align,color=c,fontsize=size,
                   weight='bold' if b else 'normal')


def panel(x,y,w=384,h=384):
    ax=plt.gcf().add_axes([x/W,1-(y+h)/H,w/W,h/H])
    ax.set_axis_off()
    return ax


def draw(x,y,im,title='',w=384,**kw):
    if title:
        label(x+w/2,y-29,title,18,INK,True,'center')
    ax=panel(x,y,w,w)
    ax.imshow(im,interpolation='nearest',**kw)
    return ax


def start(stem,v,title):
    plt.figure(figsize=(19.2,10.8),dpi=100,facecolor=BG)
    label(54,49,title,27,INK,True)
    label(1864,49,'PA-SFIR    /    ×8    /    30K     •     FFHQ  '+stem,17,TEAL,True,'right')
    panel(54,88,1810,2).imshow([[0]],cmap='Blues_r',aspect='auto',vmin=-1,vmax=0.25)


def finish(name):
    plt.savefig(OUT/(name+'.png'),dpi=100)
    plt.close()


def scale(x,y,colors,lo,mid,hi,w=512):
    panel(x,y,w,19).imshow(np.arange(256)[None],aspect='auto',cmap=colors)
    for i,txt in enumerate([lo,mid,hi]):
        label(x+w*i/2,y+44,txt,14,INK,False,['left','center','right'][i])


def table(rows,v,count=7):
    label(SIDE,142,'Whole image' if count==7 else 'Matched crop',21,TEAL,True)
    for x,t in zip([1688,1855],['Full',VS[v]]):
        label(x,198,t,16,INK,True,'right')
    for i in range(count):
        y=248+i*50+(46 if i>=5 else 0)
        if i==5:
            label(SIDE,y-47,'Face-domain evaluation',15,MUTED,True)
        label(SIDE,y,M[i],16)
        a,b=[float(r[K[i]]) for r in rows]
        win=(a>b) if i not in [2,4] else (a<b)
        for x,n,better in [(1688,a,win),(1855,b,not win)]:
            label(x,y,f'{n:.6f}',16,TEAL if better else INK,better,'right')


def haar(a):
    a=a.astype(float)
    u,v,w,z=a[::2,::2],a[::2,1::2],a[1::2,::2],a[1::2,1::2]
    return np.stack([u+v-w-z,u-v+w-z,u-v-w+z],axis=2)*.5


def rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB'))


def crop(im,r):
    x,y=int(r['x']),int(r['y'])
    return im[y:y+192,x:x+192]


def mae(a,b):
    return np.abs(a.astype(float)-b).mean(2)


def overview(stem,v,imgs,local,rows):
    start(stem,v,TITLES[v]+'   /   Full vs. '+VS[v])
    for x,im,t in zip(X,imgs,['HR reference','Full',VS[v]]):
        ax=draw(x,150,im,t)
        for i,r in enumerate(local):
            for col,lw in [('#152337',4),(['#6ffaea','#ffcf55'][i],2)]:
                ax.add_patch(Rectangle((int(r['x'])-.5,int(r['y'])-.5),192,192,
                                       fill=False,lw=lw,edgecolor=col,clip_on=False))
    e,f=[mae(im,imgs[0]) for im in imgs[1:]]
    draw(X[0],615,f-e,'Error difference',cmap='RdBu_r',vmin=-4,vmax=4)
    for x,m,k in zip(X[1:],[e,f],['Full',VS[v]]):
        draw(x,615,m,k+'   /   absolute error',cmap='magma',vmin=0,vmax=40)
        label(x+192,1037,f'RGB MAE   {m.mean():.4f}',16,MUTED,True,'center')
    label(X[0]+192,1037,VS[v]+' error − Full error',15,MUTED,True,'center')
    table(rows,v)
    label(SIDE,662,'Lower absolute error is darker',17,INK,True)
    scale(SIDE,699,'magma','0','20','40+')
    label(SIDE,817,'Which output is closer to HR?',17,INK,True)
    scale(SIDE,857,'RdBu_r','−4   '+VS[v],'0   Tie','Full   +4')
    row = next(r for r in winners if r['image']==stem+'.png' and r['variant']==v)
    gap = float(row['mean_scaled_gap'])
    label(SIDE,975,f"Full advantage   {gap:+.3f}    /    Rank {row['rank']} of 125",15,TEAL,True)
    label(SIDE,1021,'Mean scaled gap across seven metrics.',15,MUTED)
    finish(stem+'_pair')


def gain_detail(stem,v,imgs,local,lr):
    start(stem,v,'02    Spatial gain   /   Eye and mouth')
    g=np.load(OUT/(stem+'_gain.npy'))
    cmap=plt.get_cmap('PuOr_r')
    color=cmap(np.clip((g-.7)/.6,0,1))[...,:3]
    for i,(r,y) in enumerate(zip(local,[140,638])):
        for x,im,t in zip(X,imgs,['HR','Full','No Gain']):
            a=crop(im,r)
            draw(x,y,a,t+'   /   '+r['region'])
            if t!='HR':
                label(x+192,y+414,f'RGB MAE   {mae(a,crop(imgs[0],r)).mean():.4f}',14,MUTED,True,'center')
        label(246,y+414,f"192 px   /   ({r['x']}, {r['y']})",14,MUTED,True,'center')
    for i,(y,im,title) in enumerate([(150,color,'Learned gain'),(615,.53*lr/255+.47*color,'Gain over LR input')]):
        ax=draw(1410,y,im,title,346)
        for j,r in enumerate(local):
            ax.add_patch(Rectangle((int(r['x'])/8-.5,int(r['y'])/8-.5),24,24,fill=False,
                                   edgecolor='#101c28',lw=2,linestyle=['-','--'][j]))
    scale(1410,511,'PuOr_r','0.70','1.00','1.30',346)
    label(1583,997,'Full uses a learned 128 × 128 field.',15,MUTED,True,'center')
    label(1583,1033,'No Gain uses 1 at every location.',15,MUTED,False,'center')
    finish(stem+'_gain')


def wave_detail(stem,v,imgs,local,rows,writer):
    r=local[0]
    start(stem,v,'03    Haar detail   /   '+r['region'].capitalize())
    bands=[]
    for x,im,t in zip(X,imgs,['HR reference','Full','No Wavelet']):
        a=crop(im,r)
        draw(x,150,a,t)
        h=haar(a)
        bands.append(h)
        draw(x,615,np.abs(h).mean((2,3)),t+'   /   HF magnitude',cmap='magma',vmin=0,vmax=20)
    scale(72,1010,'magma','0','10','20+',344)
    table(rows,v,5)
    label(SIDE,532,'Haar coefficient error',19,INK,True)
    for i,(band,t) in enumerate(zip(bands[1:],['Full','No Wavelet'])):
        diff=np.abs(band-bands[0])
        err=diff.mean((2,3))
        draw(SIDE+i*272,624,err,t,242,cmap='magma',vmin=0,vmax=20)
        label(SIDE+i*272+121,896,f'MAE   {err.mean():.4f}',15,TEAL,True,'center')
        label(X[i+1]+192,1037,f'Mean magnitude   {np.abs(band).mean():.4f}',15,MUTED,True,'center')
        writer.writerow([stem+'.png',r['region'],t,*diff.mean((0,1,3)),err.mean()])
    label(SIDE,963,'One Haar level   /   LH, HL, HH',16,INK,True)
    label(SIDE,1006,'All maps share a 0–20 display scale.',15,MUTED)
    finish(stem+'_haar')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--sr',type=Path,required=True)
    args=p.parse_args()
    with (RUNS/'per_image.csv').open() as f:
        scores={(r['image'],r['run'][7:]):r for r in csv.DictReader(f)}
    with (OUT/'regions.csv').open() as f:
        regions=list(csv.DictReader(f))
    with (OUT/'haar.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['image','region','variant','LH_MAE','HL_MAE','HH_MAE','HF_MAE'])
        for stem,v in CASES:
            name=stem+'.png'
            imgs=[rgb(d/name) for d in [args.dataset/'ffhq_1024/test',args.sr/'full',args.sr/v]]
            assert all(im.shape==(1024,1024,3) for im in imgs)
            rows=[r for r in regions if r['image']==name]
            local=[r for r in rows if r['variant']=='full']
            overview(stem,v,imgs,local,[scores[name,k] for k in ['full',v]])
            if v=='no_gain':
                gain_detail(stem,v,imgs,local,rgb(args.dataset/'ffhq_lightweight_x8/test'/name))
            if v=='no_wavelet':
                wave_detail(stem,v,imgs,local,rows,writer)


if __name__=='__main__':
    main()
