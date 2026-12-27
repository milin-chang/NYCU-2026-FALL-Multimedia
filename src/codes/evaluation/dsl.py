"""Score 100K SR images with the official DSL-FIQA custom checkpoints."""

import argparse, csv, sys
from pathlib import Path as P
import numpy as np
from regional_io import HR, OUTPUT, cases

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--sr", type=P, required=True)
parser.add_argument("--hr", type=P, default=HR)
parser.add_argument("--repo", type=P, required=True)
parser.add_argument("--weights", type=P, required=True)
parser.add_argument("--seed-mode", choices=["filename", "fixed"], default="filename")
options = parser.parse_args()
ck = options.weights

import torch, random, types
from torchvision import transforms
from pyhocon import ConfigFactory

torch.set_num_threads(2)
path = options.repo.resolve()
sys.path.insert(0, str(path / "landmark_detection"))
import landmark_detect as ld

ld.device = "cuda"
detector = ld.MTCNN(keep_all=True, device="cuda")
ld.MTCNN = lambda **kwargs: detector
import network.models.facexformer as fxmod

original_swin = fxmod.swin_b
fxmod.swin_b = lambda **kw: original_swin(weights=None)
fx = ld.FaceXFormer().cuda().eval()
fx.load_state_dict(
    torch.load(ck / "facex.pt", map_location="cpu", weights_only=False)[
        "state_dict_backbone"
    ]
)
sys.path.insert(0, str(path))
from models.iqa import IQA, degradation_Encoder
from utils.inference_process import Normalize, ToTensor

# Upstream test_custom parses command-line arguments during import.
saved = sys.argv
try:
    sys.argv = [saved[0]]
    from test_custom import Image
finally:
    sys.argv = saved
c = ConfigFactory.parse_file(str(path / "config.conf"))["Train"]
args = types.SimpleNamespace(
    img_size=512, bbox_margin_percentage=100, results_path=(OUTPUT / "dsl").as_posix()
)
for sub in ["img", "landmark"]:
    (P(args.results_path) / sub).mkdir(exist_ok=True, parents=True)
de = degradation_Encoder()


def restore(model, n):
    state = torch.load(
        ck / "custom" / (n + ".pt"), map_location="cpu", weights_only=False
    )
    result = model.load_state_dict(state, strict=False)
    print(n, str(result)[:400])
    assert not set(result.missing_keys).intersection(dict(model.named_parameters()))
    return model.eval().cuda()


de = restore(de, "DE")
import timm

orig = timm.create_model


def create(*a, **kw):
    kw["pretrained"] = False
    return orig(*a, **kw)


timm.create_model = create
net = restore(
    IQA(
        **{
            n: c[n]
            for n in "embed_dim num_outputs dim_mlp patch_size img_size window_size depths num_heads num_tab scale freq use_landmark add_mlp".split()
        }
    ),
    "IQA",
)


@torch.no_grad()
def predict(k, p, h):
    seed = 20 + int(p.stem) if options.seed_mode == "filename" else 20
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    args.image_path = p.resolve().as_posix()
    aligned = ld.crop_and_align(args, fx)
    target = P(args.results_path) / "landmark" / (p.stem + ".npy")
    before = target.stat().st_mtime_ns if target.exists() else None
    ld.landmark_detection(args, fx, aligned)
    assert target.exists() and target.stat().st_mtime_ns != before
    img = Image(
        str(P(args.results_path) / "img" / p.name),
        "custom",
        transforms.Compose([Normalize(0.5, 0.5), ToTensor()]),
        num_crops=c["num_crops"],
        num_landmark=c["num_landmark"],
        normalization=c["normalization"],
        img_size=c["img_size"],
    )
    scores = []
    for i in range(0, 20, 5):
        patches = [img.get_patch(j) for j in range(i, i + 5)]
        x = torch.stack([a["d_img_org"] for a in patches]).cuda()
        z = torch.stack([a["landmark_org"] for a in patches]).cuda()
        style, _ = de(x)
        scores.extend(net(x, style, z).reshape(-1).cpu().tolist())
    assert len(scores) == 20 and np.isfinite(scores).all()
    return dict(dsl_fiqa=np.mean(scores))


with (OUTPUT / ("dsl_" + options.seed_mode + ".csv")).open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["scale", "model", "image", "dsl_fiqa"])
    for scale, model, p, h in cases(options.sr, options.hr):
        writer.writerow([scale, model, p.name, predict(None, p, h)["dsl_fiqa"]])
