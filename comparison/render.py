"""Run with Python, numpy, matplotlib and Pillow. See README for input paths."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

CASES = [('29721', 256, 384, 'Eye and eyebrow'),
         ('13178', 384, 576, 'Lips and teeth'),
         ('17576', 0, 224, 'Hair strands'),
         ('56980', 576, 448, 'Eyeglass frame')]
VARIANTS = ['full', 'patch64', 'no_gain', 'no_wavelet']
LABELS = ['HR reference', 'Full', 'Patch 64', 'No Gain', 'No Wavelet']
SIZE = 192
OUT = Path(__file__).resolve().parent


def render(index, case, paths, writer):
    name, x, y, title = case
    imgs = []
    for folder in paths:
        with Image.open(folder / (name + '.png')) as im:
            assert im.size == (1024, 1024)
            imgs.append(np.asarray(im.convert('RGB')))
    crops = [a[y:y+SIZE, x:x+SIZE] for a in imgs]
    errors = [np.abs(a.astype(float) - crops[0]).mean(axis=2) for a in crops]
    means = [e.mean() for e in errors]
    W, H = 2100, 1500
    ink, muted, accent = '#182c40', '#476076', '#006b65'
    fig = plt.figure(figsize=(W/100, H/100), dpi=100, facecolor='#f7f9fc')

    def label(u, v, s, size=15, color=ink, bold=False, align='left'):
        fig.text(u/W, 1-v/H, s, fontsize=size, color=color, va='center', ha=align,
                 weight='bold' if bold else 'normal')

    def axis(u, v, w=384, h=384):
        return fig.add_axes([u/W, 1-(v+h)/H, w/W, h/H])

    def tile(u, v, a, **kwargs):
        ax = axis(u, v)
        ax.imshow(a, interpolation='nearest', **kwargs)
        ax.set_axis_off()
        return ax

    label(50, 50, f'{index:02d}   /   {title}', 27, ink, True)
    label(2050, 50, f'FFHQ  {name}    /    PA-SFIR    ×8    /    30K', 17, muted, True, 'right')
    for j, (im, crop, err) in enumerate(zip(imgs, crops, errors)):
        u = 50 + j*404
        label(u+192, 116, LABELS[j], 18, ink, True, 'center')
        ax = tile(u, 145, im)
        for color, lw in [('black', 3.8), ('#66fff1', 2.0)]:
            ax.add_patch(Rectangle((x-.5, y-.5), SIZE, SIZE, fill=False,
                                   edgecolor=color, linewidth=lw, clip_on=False))
        tile(u, 562, crop)
        if j:
            tile(u, 1024, err, cmap='magma', vmin=0, vmax=40)
            label(u+192, 985, f'MAE  {means[j]:.4f}', 17,
                  accent if means[j]==min(means[1:]) else ink, True, 'center')
            writer.writerow([name+'.png', x, y, SIZE, SIZE, VARIANTS[j-1], means[j],
                             means[j]-means[1], (err>40).mean()])
    label(50, 1055, 'Absolute error', 20, ink, True)
    label(50, 1110, 'Mean over RGB channels', 15, muted)
    label(50, 1150, 'Lower MAE is better', 15, muted)
    ax = axis(52, 1210, 346, 28)
    ax.imshow(np.arange(256)[None,:], cmap='magma', aspect='auto', extent=(0,40,0,1))
    ax.set_axis_off()
    for i in range(5):
        label(53+i*86, 1265, str(i*10)+('+' if i==4 else ''), 13, muted, align='center' if i else 'left')
    label(50, 1330, 'Fixed scale for every crop', 15, muted)
    label(50, 1370, 'MAE uses unclipped values', 15, muted)
    label(50, 1456, f'Crop origin  ({x}, {y})     /     192 × 192 px     /     2× at native figure size', 15, muted)
    label(2050, 1456, 'Lowest crop MAE in teal', 15, accent, True, 'right')
    fig.savefig(OUT / (name+'.png'), dpi=100)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--hr', type=Path, required=True)
    parser.add_argument('--sr', type=Path, required=True)
    args = parser.parse_args()
    folders = [args.hr] + [args.sr / v for v in VARIANTS]
    with (OUT/'crops.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['image','x','y','width','height','variant','mae','mae_minus_full','fraction_over_40'])
        for i, case in enumerate(CASES, 1):
            render(i, case, folders, writer)
