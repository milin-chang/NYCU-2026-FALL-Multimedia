"""Use the same --source layout as render.py."""
import argparse
import base64
import csv
import io
import json

import numpy as np
from PIL import Image
import render as r
from render import OUT, ROOT, Figure, INK, GREEN, SOFT

# Scale, filename stem, top-left HR coordinate, inspection cue.
CASES = [
    (4,'24080',800,296,'Crossing hair strands'),
    (4,'00739',832,344,'Light strand over dark hair'),
    (8,'31882',368,448,'Catchlights under the eyelid'),
    (8,'21686',424,480,'Edge of the nose pad'),
    (4,'56586',608,448,'Catchlight and upper eyelid'),
    (4,'10129',280,480,'Reflections in sunglasses'),
    (8,'34236',320,456,'Reflection in the iris'),
    (8,'17576',104,192,'Fine parallel hair strands'),
]


def encoded(a):
    buf=io.BytesIO()
    Image.fromarray(a).save(buf,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()


def grid(items,filename):
    fig=Figure(1930,136+len(items)*432+68)
    for i,label in enumerate(['Location','SwinIR-S','PA-SFIR','HR reference']):
        fig.text(228+i*414,64,label,26,GREEN if i==2 else INK,True)
    for j,(row,imgs) in enumerate(items):
        y=115+j*432
        fig.image(36,y,384,imgs[0],(row['x'],row['y']))
        for i,a in enumerate(imgs[1:]):
            fig.image(450+i*414,y,384,a)
        if j:fig.rect(36,y-24,1858,2,'#dbE4e9')
        fig.text(1798,y+46,f"×{row['scale']}",29,INK,True)
        fig.text(1798,y+92,row['image'],17,SOFT)
        for n,metric in enumerate(('DSL-FIQA','TOPIQ-FR')):
            fig.text(1798,y+166+n*108,metric,17,INK,True)
            fig.text(1798,y+207+n*108,f"+{row[metric]:.2f}%",21,GREEN,True)
    fig.text(965,fig.h-56,'64 × 64 aligned crops     /     6× display     /     Percentages compare full-image scores to SwinIR-S',19,SOFT)
    fig.save(filename)


def slide(row,imgs):
    f=Figure(1920,1080)
    f.text(52,60,f"×{row['scale']}    /    {row['cue']}",30,INK,True,'left')
    f.text(1864,60,'FFHQ   '+row['image']+'      /      100K EMA',20,SOFT,True,'right')
    f.rect(54,109,1812,2,'#dbe4ea')
    for j,(label,a) in enumerate(zip(['SwinIR-S','PA-SFIR','HR reference'],imgs[1:])):
        x=54+j*618
        f.text(x+288,163,label,24,GREEN if j==1 else INK,True)
        f.image(x,213,576,a)
    f.text(54,864,'Whole-image change',20,INK,True,'left')
    f.text(54,923,'PA-SFIR vs. SwinIR-S',18,SOFT,False,'left')
    for i,k in enumerate(['DSL-FIQA','TOPIQ-FR']):
        x=670+i*618
        f.rect(x,829,576,135,'#e7f6f2')
        f.text(x+288,868,f"{k}   +{row[k]:.2f}%",22,GREEN,True)
        f.text(x+288,922,f"{row[k+'_swin']:.6f}   →   {row[k+'_pa']:.6f}",19,INK)
    f.text(54,1019,f"Crop origin ({row['x']}, {row['y']})     /     64 × 64 pixels at 9×     /     Nearest-neighbor display",17,SOFT,False,'left')
    f.save(OUT/f"detail_x{row['scale']}_{row['image']}")


def main(source):
    r.N=64
    with (OUT/'rankings.csv').open() as f:
        scores={(int(t['scale']),t['image'],t['metric']):t for t in csv.DictReader(f)}
    items=[]
    samples=[]
    for s,k,x,y,cue in CASES:
        row=dict(scale=s,image=k+'.png',x=x,y=y,side=64,cue=cue)
        for key,label in r.METRICS.items():
            t=scores[s,row['image'],key]
            row[label]=float(t['relative_percent'])
            row[label+'_swin']=float(t['swinir_s'])
            row[label+'_pa']=float(t['pa_sfir'])
            assert row[label]>0
        _,_,a,b,hr=r.load(row,source)
        imgs=[hr]+[z[y:y+64,x:x+64] for z in (a,b,hr)]
        for key,im in zip(['swin','pa'],imgs[1:3]):
            row[key+'_rgb_rmse']=float(np.sqrt(np.mean((im.astype(float)-imgs[3])**2)))
        assert row['pa_rgb_rmse']<row['swin_rgb_rmse']
        items.append((row,imgs))
        samples.append(dict(**row,images=[encoded(a) for a in imgs[1:]]))
        if len(items)<=4:slide(row,imgs)
    grid(items[:4],ROOT/'docs/teaser_gallery.png')
    for s in (4,8):
        grid([a for a in items if a[0]['scale']==s],OUT/f'visible_x{s}.png')
    with (OUT/'visible.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0][0]),lineterminator='\n')
        w.writeheader()
        w.writerows(v for v,_ in items)
    template=(OUT/'viewer.template').read_text(encoding='utf8')
    (OUT/'compare.html').write_text(template.replace('SAMPLES_JSON',json.dumps(samples)),encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=r.Path,default=ROOT)
    main(parser.parse_args().source)
