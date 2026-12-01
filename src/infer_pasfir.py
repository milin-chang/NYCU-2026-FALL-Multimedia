"""Restore an LR RGB image using a locally obtained EMA checkpoint."""
import argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from benchmark_swinir import PA_SFIR, make_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Prepared model input LR PNG")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True, help="best.pth or archived checkpoint")
    parser.add_argument("--scale", type=int, choices=(4, 8), required=True, help="Generator upscale, not effective degradation factor")
    parser.add_argument("--model", choices=("pasfir", "baseline"), default="pasfir")
    args=parser.parse_args()
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=make_model(PA_SFIR if args.model=="pasfir" else "baseline",upscale=args.scale).eval()
    checkpoint=torch.load(args.weights,map_location="cpu",weights_only=False)
    model.load_state_dict(checkpoint["ema"]);model.to(device)
    with Image.open(args.input) as src:
        pixels=np.asarray(src.convert("RGB")).copy()
    lr=torch.from_numpy(pixels).permute(2,0,1).unsqueeze(0).to(device,dtype=torch.float32)/255
    with torch.inference_mode(),torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
        sr=model(lr)
    array=sr.float().clamp(0,1).mul(255).round().byte().squeeze(0).permute(1,2,0).cpu().numpy()
    args.output.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(array).save(args.output)
    print(f"{args.output} | checkpoint step {checkpoint['step']}")


if __name__=="__main__":main()
