from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F


def conv(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(b, b, 3, padding=1),
        nn.ReLU(),
    )


class UNet(nn.Module):
    def __init__(self, attention=False):
        super().__init__()
        self.enc = conv(1, 8)
        self.mid = conv(8, 16)
        self.deep = conv(16, 32)
        self.up = conv(48, 16)
        self.head = nn.Sequential(conv(24, 8), nn.Conv2d(8, 1, 1))
        self.gate = (
            nn.Sequential(
                nn.Conv2d(24, 8, 1), nn.ReLU(), nn.Conv2d(8, 1, 1), nn.Sigmoid()
            )
            if attention
            else None
        )

    def forward(self, x):
        a = self.enc(x)
        b = self.mid(F.max_pool2d(a, 2))
        c = self.deep(F.max_pool2d(b, 2))
        d = self.up(torch.cat([b, F.interpolate(c, size=b.shape[-2:])], 1))
        u = F.interpolate(d, size=a.shape[-2:])
        if self.gate is not None:
            a = a * self.gate(torch.cat([a, u], 1))
        return self.head(torch.cat([a, u], 1))


def models():
    return {"Threshold": None, "UNet": UNet(), "GatedUNet": UNet(True)}


def objective(z, y):
    return (
        F.binary_cross_entropy_with_logits(z, y)
        + 1
        - (2 * (z.sigmoid() * y).sum() + 1) / (z.sigmoid().sum() + y.sum() + 1)
    )


def predict(net, x):
    return (x > 0.5).float() if net is None else net(x).sigmoid()


def metrics(p, y):
    p = p >= 0.5
    t = y >= 0.5
    hit = (p & t).sum()
    return dict(
        Dice=(2 * hit + 1e-8) / (p.sum() + t.sum() + 1e-8),
        IoU=(hit + 1e-8) / ((p | t).sum() + 1e-8),
        precision=hit / max(1, p.sum()),
        recall=hit / max(1, t.sum()),
    )


def dataset(folder=None):
    rng = np.random.default_rng(22)
    if folder:

        def pairs(part):
            base = folder / part

            def read(path, mode):
                return (
                    np.array(Image.open(path).convert("L").resize((64, 64), mode)) / 255
                )

            return [
                (
                    read(f, Image.Resampling.BILINEAR),
                    read(base / "masks" / f.name, Image.Resampling.NEAREST) > 0.5,
                )
                for f in sorted((base / "images").glob("*.png"))
            ]

        train, test = pairs("train"), pairs("test")
        if not train or len(test) < 3:
            raise ValueError("Need train pairs and at least three test pairs")
        split = len(train)
        samples = train + test
    else:
        split = 128
        samples = []
        y, x = np.mgrid[:64, :64]
        for _ in range(160):
            a, b = rng.integers(19, 45, 2)
            h, w = rng.integers(6, 17, 2)
            mask = ((x - a) / h) ** 2 + ((y - b) / w) ** 2 < 1
            scan = (
                0.14
                + 0.17 * x / 64
                + mask * rng.uniform(0.27, 0.56)
                + rng.normal(0, 0.12, x.shape)
            )
            samples.append((np.clip(scan, 0, 1), mask))
    return *(
        torch.tensor(np.stack(z), dtype=torch.float32)[:, None] for z in zip(*samples)
    ), split


def run(epochs=6, folder=None):
    torch.set_num_threads(2)
    torch.manual_seed(27)
    x, y, split = dataset(folder)
    rows = []
    images = {"Input": x[split:], "Target": y[split:]}
    for name, net in models().items():
        if net is not None:
            opt = torch.optim.Adam(net.parameters(), lr=0.003)
            for _ in range(epochs):
                for ids in torch.randperm(split).split(8):
                    opt.zero_grad()
                    loss = objective(net(x[ids]), y[ids])
                    loss.backward()
                    opt.step()
            net.eval()
            Path("runs").mkdir(exist_ok=True)
            torch.save(net.state_dict(), f"runs/{name}.pt")
        with torch.no_grad():
            pred = predict(net, x[split:])
        images[name] = pred
        for i, (p, t) in enumerate(zip(pred, y[split:])):
            rows.append(
                dict(model=name, sample=i, **metrics(p[0].numpy(), t[0].numpy()))
            )
    fig, axes = plt.subplots(3, len(images), figsize=(12, 7), squeeze=False)
    for j, (key, arr) in enumerate(images.items()):
        for i in range(3):
            ax = axes[i, j]
            ax.imshow(arr[i, 0], cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
            if i == 0:
                ax.set_title(key)
    fig.tight_layout()
    fig.savefig("comparison.png", dpi=120)
    plt.close(fig)
    df = pd.DataFrame(rows)
    df.to_csv("scores.csv", index=False)
    print(df.groupby("model").mean().drop(columns="sample"))
    return df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()
    run(args.epochs, args.folder)
