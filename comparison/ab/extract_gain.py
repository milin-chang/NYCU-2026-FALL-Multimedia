"""Extract the shared gain from a trusted local Full training checkpoint."""
from pathlib import Path
import sys
import argparse
import numpy as np
from PIL import Image
import torch

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1] / 'src'))
from benchmark_swinir import make_model, PA_SFIR


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--lr', type=Path, required=True)
    args = parser.parse_args()
    model = make_model(PA_SFIR, upscale=8)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    assert state['step'] == 30000
    model.load_state_dict(state['ema'], strict=True)
    model.cuda().eval()
    for name in ['16642', '44600']:
        rgb = np.array(Image.open(args.lr / (name+'.png')).convert('RGB'))
        assert rgb.shape == (128,128,3)
        x = torch.from_numpy(rgb).permute(2,0,1)[None].cuda().float()/255
        with torch.autocast('cuda', dtype=torch.bfloat16):
            feat = model.conv_first((x - model.mean.to(x)) * model.img_range)
            gain = model.perception(feat).float().cpu().numpy()[0,0]
        assert gain.shape == (128,128) and abs(gain.mean()-1)<0.001
        print(name, gain.min(), gain.mean(), gain.max())
        np.save(OUT / (name+'_gain.npy'), gain)


if __name__ == '__main__':
    main()
