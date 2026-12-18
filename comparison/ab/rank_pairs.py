"""Rank matched whole-image differences, with positive values favoring Full."""
import csv
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
with (OUT/'../../reports/rescore_30k/per_image.csv').open() as f:
    rows = list(csv.DictReader(f))
metrics = list(rows[0])[2:]
names = sorted({r['image'] for r in rows})
values = {(r['run'][7:],r['image']):[float(r[m]) for m in metrics] for r in rows}
assert len(names)==125 and len(values)==len(rows)==500
sign = np.array([-1 if m in ('lpips','pieapp') else 1 for m in metrics])
with (OUT/'ranking.csv').open('w',newline='') as f, (OUT/'extremes.csv').open('w',newline='') as g:
    ranking, extrema = [csv.writer(stream,lineterminator='\n') for stream in (f,g)]
    ranking.writerow(['variant','image','rank','mean_scaled_gap','full_wins']+[m+'_advantage' for m in metrics])
    extrema.writerow(['variant','metric','sd','max_image','max_advantage','min_image','min_advantage','largest_absolute_image'])
    for variant in ('patch64','no_gain','no_wavelet'):
        diff = np.array([np.subtract(values['full',n],values[variant,n]) for n in names])*sign
        sd = diff.std(0,ddof=1)
        assert np.all(sd>0) and np.isfinite(diff).all()
        score = (diff/sd).mean(1)
        idx = np.argsort(-score,kind='stable')
        for rank,i in enumerate(idx,1):
            ranking.writerow([variant,names[i],rank,score[i],sum(diff[i]>0),*diff[i]])
            if rank in (1,125): print(variant,names[i],round(score[i],3),sum(diff[i]>0),diff[i].round(5))
        for m,s,d in zip(metrics,sd,diff.T):
            extrema.writerow([variant,m,s,names[d.argmax()],d.max(),names[d.argmin()],d.min(),names[np.abs(d).argmax()]])
