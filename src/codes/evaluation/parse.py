"""Generate face parsing masks using the original BiSeNet label groups."""

import argparse, json, sys
import cv2
import numpy as np
from pathlib import Path as P
from regional_io import HR, OUTPUT, cases

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--hr", type=P, default=HR)
parser.add_argument("--repo", type=P, required=True)
parser.add_argument("--weights", type=P, required=True)
args = parser.parse_args()
ck = args.weights
ids = sorted({h.name for _, _, _, h in cases(P("."), args.hr)})
d = OUTPUT / "masks"
d.mkdir(exist_ok=True, parents=True)

import torch
from PIL import Image

sys.path.insert(0, str(args.repo))
from model import BiSeNet

torch.set_num_threads(2)
torch.hub.set_dir(str(ck.parent))
torch.utils.model_zoo.load_url = lambda *a, **kw: torch.load(
    ck / "resnet18-5c106cde.pth", map_location="cpu", weights_only=True
)
net = BiSeNet(n_classes=19)
net.load_state_dict(
    torch.load(ck / "79999_iter.pth", map_location="cpu", weights_only=True)
)
net.eval()
regions = {
    "face": [1, 2, 3, 4, 5, 10, 11, 12, 13],
    "eyes": [4, 5],
    "eyebrows": [2, 3],
    "nose": [10],
    "lips": [11, 12, 13],
    "skin": [1],
    "hair": [17],
    "background": [0],
}
with torch.no_grad():
    for f in ids:
        a = (
            np.asarray(
                Image.open(args.hr / f).resize((512, 512), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
            / 255
        )
        x = torch.from_numpy(
            ((a - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).astype("float32")
        ).permute(2, 0, 1)[None]
        mask = net(x)[0][0].numpy().argmax(0).astype("uint8")
        mask = cv2.resize(mask, (1024, 1024), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(d / f), mask)
        info = {}
        for name, cats in regions.items():
            y, x = np.where(np.isin(mask, cats))
            n = len(y)
            box = None
            if n >= 256:
                x0, y0, x1, y1 = map(int, [x.min(), y.min(), x.max() + 1, y.max() + 1])
                if min(x1 - x0, y1 - y0) >= 8:
                    pad = max(16, int(0.1 * max(x1 - x0, y1 - y0)))
                    box = [
                        max(0, x0 - pad),
                        max(0, y0 - pad),
                        min(1024, x1 + pad),
                        min(1024, y1 + pad),
                    ]
            info[name] = dict(classes=cats, count=n, box=box)
        (d / (f + ".json")).write_text(json.dumps(info))
