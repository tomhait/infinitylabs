"""Write data_manifest.csv from the official train and validation lists.

Validation barely contains dirt, standing water, vehicles, small objects,
asphalt, buildings, and fences. For each of those raw classes, a later
block of the training sequence that holds the most of it is held out.
A training frame within 10 indexes of a holdout frame in the same sequence
is a buffer. Buffers are left out of the file.

Roles:
    train       the remaining training frames, used to fit the network
    selection   every validation frame, used to choose the epoch
    evaluation  every validation frame again, plus the holdout

Example:
    python make_manifest.py --images /path/to/Rellis-3D --lists /path/to/lists
"""

import argparse
import bisect
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from labels import LUT, RAW_NAMES

INDEX_GAP = 10


def read_list(path):
    pairs = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line:
            image_rel, mask_rel = line.split()
            pairs.append((image_rel, mask_rel))
    return pairs


def frame_index(image_rel):
    name = Path(image_rel).name
    digits = name.split("-", 1)[0].removeprefix("frame")
    return image_rel.split("/", 1)[0], int(digits)


def scan(pairs, images, split):
    rows = []
    for image_rel, mask_rel in pairs:
        seq, index = frame_index(image_rel)
        with Image.open(images / mask_rel) as mask:
            raw = np.asarray(mask)
        counts = np.bincount(raw.ravel(), minlength=256)
        rows.append((split, image_rel, mask_rel, seq, index, counts))
    return rows


def class_rows(rows, raw_id, seq=None):
    chosen = [
        i for i, row in enumerate(rows)
        if row[0] == "train" and row[5][raw_id] >= 100 and (seq is None or row[3] == seq)
    ]
    chosen.sort(key=lambda i: rows[i][4])
    return chosen


def sequence_rows(rows, seq, drop_tail):
    chosen = [i for i, row in enumerate(rows) if row[0] == "train" and row[3] == seq]
    chosen.sort(key=lambda i: rows[i][4])
    if drop_tail and seq == "00000":
        chosen = chosen[:-30]
    return chosen


def holdout_block(rows, raw_id):
    """Later contiguous block in the sequence with the most pixels of this class."""
    grouped = defaultdict(list)
    for i in class_rows(rows, raw_id):
        grouped[rows[i][3]].append(i)
    seq = max(grouped, key=lambda name: int(sum(rows[i][5][raw_id] for i in grouped[name])))
    full = sequence_rows(rows, seq, drop_tail=False)
    eligible = sequence_rows(rows, seq, drop_tail=True)
    allowed = set(eligible)
    frames = [i for i in grouped[seq] if i in allowed]
    later = frames[len(frames) // 2:]
    position = {i: k for k, i in enumerate(eligible)}
    block = eligible[position[later[0]]:position[later[-1]] + 1]
    cap = max(1, int(round(0.15 * len(full))))
    if len(block) > cap:
        end = position[later[-1]]
        block = eligible[max(0, end - cap + 1):end + 1]
    return block


def choose(rows):
    train_ids = [i for i, row in enumerate(rows) if row[0] == "train"]
    rare = []
    for raw_id in sorted(RAW_NAMES):
        if raw_id == 0:
            continue
        train_px = int(sum(rows[i][5][raw_id] for i in train_ids))
        val_ids = [i for i, row in enumerate(rows) if row[0] == "val"]
        val_px = int(sum(rows[i][5][raw_id] for i in val_ids))
        val_frames = sum(rows[i][5][raw_id] >= 100 for i in val_ids)
        if train_px >= 100 and (val_px < 1000 or val_frames < 5):
            rare.append(raw_id)

    planned = []
    for raw_id in rare:
        block = holdout_block(rows, raw_id)
        planned.append((len(block), raw_id, block))
    planned.sort()

    holdout = set()
    for _length, raw_id, block in planned:
        frames = class_rows(rows, raw_id)
        pixels_all = int(sum(rows[i][5][raw_id] for i in train_ids))
        pixels_held = int(sum(rows[i][5][raw_id] for i in holdout))
        covered = sum(i in holdout for i in frames)
        need = 20 if len(frames) >= 30 else max(1, len(frames) // 2)
        if not (covered >= need and pixels_held / pixels_all >= 0.15):
            holdout.update(block)

    by_seq = defaultdict(list)
    for i in holdout:
        by_seq[rows[i][3]].append(rows[i][4])
    for seq in by_seq:
        by_seq[seq].sort()

    buffer = set()
    for i in train_ids:
        if i in holdout or rows[i][3] not in by_seq:
            continue
        held = by_seq[rows[i][3]]
        index = rows[i][4]
        pos = bisect.bisect_left(held, index)
        near = (pos < len(held) and held[pos] - index <= INDEX_GAP) or (
            pos > 0 and index - held[pos - 1] <= INDEX_GAP
        )
        if near:
            buffer.add(i)

    fit = [i for i in train_ids if i not in holdout and i not in buffer]
    val = [i for i, row in enumerate(rows) if row[0] == "val"]
    return fit, sorted(holdout), val, len(buffer)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--lists", type=Path, required=True, help="folder that contains train.lst and val.lst")
    parser.add_argument("--out", type=Path, default=Path("data_manifest.csv"))
    args = parser.parse_args()

    rows = scan(read_list(args.lists / "train.lst"), args.images, "train")
    rows += scan(read_list(args.lists / "val.lst"), args.images, "val")
    fit, holdout, val, n_buffer = choose(rows)

    manifest = []
    for i in fit:
        manifest.append((rows[i][1], rows[i][2], "train"))
    for i in val:
        manifest.append((rows[i][1], rows[i][2], "selection"))
        manifest.append((rows[i][1], rows[i][2], "evaluation"))
    for i in holdout:
        manifest.append((rows[i][1], rows[i][2], "evaluation"))
    manifest.sort(key=lambda row: (row[2], row[0]))

    with args.out.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_path", "mask_path", "role"])
        writer.writerows(manifest)
    print(f"train {len(fit)}  buffer unused {n_buffer}  holdout {len(holdout)}  validation {len(val)}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
