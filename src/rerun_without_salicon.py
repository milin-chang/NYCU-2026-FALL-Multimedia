from pathlib import Path
import sys
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import pandas as pd
import torch
from prepare_original_samples import prepare_original_subsets

import attention_eval_utils as ae

BASE = Path(__file__).resolve().parent
OUT = BASE / 'results_no_salicon'
# Preserve the original four cases and add two ViT cases for balanced dataset/model coverage.
CASES = [
    ('MIT1003', 'resnet', 'i2277207572'),
    ('MIT1003', 'resnet', 'i2273330095'),
    ('CAT2000', 'resnet', 'BlackWhite_053'),
    ('CAT2000', 'vit', 'LineDrawing_039'),
    ('MIT1003', 'vit', 'i1275003744'),
    ('CAT2000', 'vit', 'Fractal_127'),
]
LABELS = {'resnet': 'ResNet-50', 'vit': 'ViT-B/16'}
METHODS = {'resnet': 'Grad-CAM', 'vit': 'Attention Rollout'}

def cached_cases():
    data = BASE / 'datasets' / 'original_subsets'
    samples = {'MIT1003': [], 'CAT2000': []}
    for dataset, _, image_id in CASES:
        if dataset == 'MIT1003':
            root = data / dataset
            rgb = next((root / 'ALLSTIMULI').glob(f'{image_id}.*'))
            sal = root / 'ALLFIXATIONMAPS' / f'{image_id}_fixMap.jpg'
            fix = root / 'ALLFIXATIONMAPS' / f'{image_id}_fixPts.jpg'
        else:
            category, stem = image_id.rsplit('_', 1)
            root = data / dataset / 'trainSet'
            rgb = next((root / 'Stimuli' / category).glob(f'{stem}.*'))
            sal = next((root / 'FIXATIONMAPS' / category).glob(f'{stem}.*'))
            fix = root / 'FIXATIONLOCS' / category / f'{stem}.mat'
        if not all(x.is_file() for x in (rgb, sal, fix)):
            raise FileNotFoundError(f'Missing cached sample: {dataset}/{image_id}')
        samples[dataset].append(dict(image_id=image_id, image_path=rgb, sal_path=sal, fix_path=fix))
    return samples


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    if '--cases-only' in sys.argv:
        samples = cached_cases()
    else:
        samples = prepare_original_subsets()
        for dataset, items in samples.items():
            ae.run_evaluation_pipeline(dataset, items, OUT / dataset)
    device = ae.get_device()
    models = {'resnet': ae.ResNet50GradCAM(device), 'vit': ae.ViTAttentionRollout(device)}
    fig = plt.figure(figsize=(15, 9.0), facecolor='white')
    gs = GridSpec(3, 2, figure=fig, left=.025, right=.975, top=.91, bottom=.035, wspace=.075, hspace=.28)
    fig.suptitle('Six Representative Low-Alignment Cases: MIT1003 and CAT2000', fontsize=19, fontweight='bold', y=.98)
    rows=[]
    for n, (dataset, prefix, image_id) in enumerate(CASES, 1):
        item = next(i for i in samples[dataset] if i['image_id']==image_id)
        rgb = ae.load_rgb_image(item['image_path'])
        human = ae.load_gray_map(item['sal_path'])
        fix, actual = ae.load_binary_fixation_map(item['fix_path'], human)
        heat, pred, conf = models[prefix].explain(rgb)
        scores = ae.compute_all_metrics(heat, human, fix)
        rows.append(dict(case=n,dataset=dataset,model=LABELS[prefix],method=METHODS[prefix],image_id=image_id,prediction=pred,confidence=conf,used_real_fixation=actual,**scores))
        group = gs[(n-1)//2,(n-1)%2].subgridspec(1,3,wspace=.07)
        tiles=[rgb.resize(ae.EVAL_SIZE), ae.overlay_heatmap(rgb,human), ae.overlay_heatmap(rgb,heat)]
        titles=[f'Case {n} | {dataset} | {LABELS[prefix]}\n{image_id}',f'Human saliency\nPred: {pred} ({conf:.2f})',f'{METHODS[prefix]}\nCC={scores["CC"]:.3f} | NSS={scores["NSS"]:.3f}']
        for j, (tile,title) in enumerate(zip(tiles,titles)):
            ax=fig.add_subplot(group[0,j]); ax.imshow(tile); ax.set_title(title,fontsize=9,fontweight='bold' if j==0 else 'normal',pad=5); ax.set_xticks([]); ax.set_yticks([])
    fig.savefig(OUT/'figure2_six_cases.png',dpi=235,bbox_inches='tight',pad_inches=.14); plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT/'figure2_case_scores.csv',index=False,encoding='utf-8-sig')
    print(pd.DataFrame(rows).to_string(index=False),flush=True)
    print('RERUN_COMPLETE',flush=True)

if __name__=='__main__': main()

