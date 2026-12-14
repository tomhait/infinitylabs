"""Train the submitted network.

The fit rows of data_manifest.csv are the training images. The selection
rows choose the epoch. Training and predict() both use 512×320.
The shipped weights are epoch 8 of this run.

Example:
    python train.py --images /path/to/Rellis-3D --manifest data_manifest.csv
"""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms import ColorJitter

from labels import LUT
from model import UNet

HEIGHT = 320
WIDTH = 512
BATCH = 8
MAX_EPOCHS = 12
MIN_EPOCHS = 6
PATIENCE = 4
SEED = 0
OBSTACLE_CLASSES = (3, 6)
_COLOR = ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05)


def read_manifest(path):
    rows = {"train": [], "selection": []}
    seen_selection = set()
    for line in Path(path).read_text().splitlines()[1:]:
        image_rel, mask_rel, role = line.split(",")
        if role == "train":
            rows["train"].append((image_rel, mask_rel))
        elif role == "selection" and image_rel not in seen_selection:
            seen_selection.add(image_rel)
            rows["selection"].append((image_rel, mask_rel))
    return rows["train"], rows["selection"]


def load_pair(images, image_rel, mask_rel):
    with Image.open(images / image_rel) as image:
        rgb = np.asarray(image.convert("RGB"))
    with Image.open(images / mask_rel) as mask:
        raw = np.asarray(mask)
    task = LUT[raw]
    task[task == 254] = 255
    return rgb, task


def augment(image, mask):
    image_im = Image.fromarray(image)
    mask_im = Image.fromarray(mask)
    if random.random() < 0.5:
        image_im = image_im.transpose(Image.FLIP_LEFT_RIGHT)
        mask_im = mask_im.transpose(Image.FLIP_LEFT_RIGHT)
    scale = random.uniform(0.5, 1.5)
    scaled = (
        max(1, int(round(image_im.width * scale))),
        max(1, int(round(image_im.height * scale))),
    )
    image_im = image_im.resize(scaled, Image.BILINEAR)
    mask_im = mask_im.resize(scaled, Image.NEAREST)
    pad_w = max(0, WIDTH - image_im.width)
    pad_h = max(0, HEIGHT - image_im.height)
    if pad_w or pad_h:
        canvas = Image.new("RGB", (image_im.width + pad_w, image_im.height + pad_h))
        canvas.paste(image_im, (0, 0))
        image_im = canvas
        label = Image.new("L", canvas.size, color=255)
        label.paste(mask_im, (0, 0))
        mask_im = label
    x0 = random.randint(0, image_im.width - WIDTH)
    y0 = random.randint(0, image_im.height - HEIGHT)
    box = (x0, y0, x0 + WIDTH, y0 + HEIGHT)
    image_im = _COLOR(image_im.crop(box))
    mask_im = mask_im.crop(box)
    return np.asarray(image_im), np.asarray(mask_im)


def resize_pair(image, mask):
    image_im = Image.fromarray(image).resize((WIDTH, HEIGHT), Image.BILINEAR)
    mask_im = Image.fromarray(mask).resize((WIDTH, HEIGHT), Image.NEAREST)
    return np.asarray(image_im), np.asarray(mask_im)


class Frames(torch.utils.data.Dataset):
    def __init__(self, pairs, images, train):
        self.pairs = pairs
        self.images = images
        self.train = train

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image, mask = load_pair(self.images, *self.pairs[index])
        image, mask = augment(image, mask) if self.train else resize_pair(image, mask)
        array = np.asarray(image, dtype=np.float32)
        tensor = torch.from_numpy(array).permute(2, 0, 1).div_(255.0)
        mean = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
        std = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
        task = torch.from_numpy(np.array(mask, copy=True).astype(np.int64))
        return (tensor - mean) / std, task


def dice_loss(logits, target):
    """One minus the mean soft Dice of classes 3 and 6, when the class is present."""
    valid = (target != 255).unsqueeze(1)
    probs = logits.softmax(dim=1)
    one_hot = torch.nn.functional.one_hot(target.clamp(0, 6), 7).permute(0, 3, 1, 2).float()
    probs = probs * valid
    one_hot = one_hot * valid
    dims = (0, 2, 3)
    intersection = (probs * one_hot).sum(dims)
    denom = probs.sum(dims) + one_hot.sum(dims)
    dice = (2 * intersection + 1) / (denom + 1)
    present = one_hot.sum(dims) > 0
    keep = torch.zeros(7, dtype=torch.bool, device=logits.device)
    keep[list(OBSTACLE_CLASSES)] = True
    keep = keep & present
    if not bool(keep.any()):
        return logits.sum() * 0
    return 1 - dice[keep].mean()


def mean_iou(network, loader, device):
    network.eval()
    confusion = np.zeros((7, 7), dtype=np.int64)
    with torch.inference_mode():
        for images, masks in loader:
            pred = network(images.to(device)).argmax(dim=1).cpu().numpy()
            true = masks.numpy()
            valid = true < 7
            flat = 7 * true[valid] + pred[valid]
            confusion += np.bincount(flat, minlength=49).reshape(7, 7)
    network.train()
    tp = np.diag(confusion).astype(np.float64)
    denom = confusion.sum(axis=1) + confusion.sum(axis=0) - tp
    scores = np.divide(tp, denom, out=np.full(7, np.nan), where=denom > 0)
    return float(scores[~np.isnan(scores)].mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True, help="folder that contains 00000/ ... 00004/")
    parser.add_argument("--manifest", type=Path, default=Path("data_manifest.csv"))
    parser.add_argument("--out", type=Path, default=Path("weights") / "retrained.pt")
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cpu")
    fit, val = read_manifest(args.manifest)
    train_loader = DataLoader(Frames(fit, args.images, True), batch_size=BATCH, shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(Frames(val, args.images, False), batch_size=BATCH, shuffle=False, num_workers=0)

    network = UNet(imagenet=True).to(device)
    encoder, decoder = [], []
    for name, param in network.named_parameters():
        (encoder if name.startswith(("stem", "layer")) else decoder).append(param)
    optimizer = torch.optim.AdamW(
        [{"params": encoder, "lr": 1e-4}, {"params": decoder, "lr": 1e-3}],
        weight_decay=1e-4,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=255)

    best_score = -1.0
    best_epoch = 0
    stale = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, MAX_EPOCHS + 1):
        network.train()
        for images, masks in train_loader:
            optimizer.zero_grad(set_to_none=True)
            images = images.to(device)
            masks = masks.to(device)
            logits = network(images)
            loss = criterion(logits, masks) + dice_loss(logits, masks)
            loss.backward()
            optimizer.step()
        schedule.step()
        score = mean_iou(network, val_loader, device)
        print(f"epoch {epoch:02d}  validation mIoU {score:.3f}", flush=True)
        if score > best_score:
            best_score = score
            best_epoch = epoch
            stale = 0
            torch.save(network.state_dict(), args.out)
        else:
            stale += 1
        if epoch >= MIN_EPOCHS and stale >= PATIENCE:
            break
    print(f"kept epoch {best_epoch}  wrote {args.out}")


if __name__ == "__main__":
    main()
