"""Consecutive KITTI-MOTS clips with aligned RGB and persistent instance IDs."""

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


TRAIN_SEQUENCES = ("0000", "0001", "0003", "0004", "0005", "0009", "0011", "0012",
                   "0015", "0017", "0019", "0020")
VAL_SEQUENCES = ("0002", "0006", "0007", "0008", "0010", "0013", "0014", "0016", "0018")
SEQUENCE_LENGTHS = dict(zip(
    (f"{i:04d}" for i in range(21)),
    (154, 447, 233, 144, 314, 297, 270, 800, 390, 803, 294, 373, 78, 340, 106,
     376, 209, 145, 339, 1059, 837)))
IGNORE_ID = 10000
assert sum(SEQUENCE_LENGTHS[s] for s in TRAIN_SEQUENCES) == 5027
assert sum(SEQUENCE_LENGTHS[s] for s in VAL_SEQUENCES) == 2981


class KittiMOTSTrackClips(Dataset):
    """``group_size`` P frames plus one I frame; validation has no random flip.

    Roots contain ``<sequence>/<frame:06d>.png``. Persistent IDs retain their full
    KITTI value (class * 1000 + instance); ignore remains 10000, background is 0.
    Every crop is shared by the RGB frames and maps. Train crops prefer an object
    visible throughout the clip; validation uses the image center.
    """

    def __init__(self, images_root, masks_root, split="train", group_size=2,
                 crop_size=256, hflip=True, seed=17):
        if split not in ("train", "val"):
            raise ValueError("split must be 'train' or 'val'")
        if group_size < 1 or crop_size < 1:
            raise ValueError("group_size and crop_size must be positive")
        self.images_root, self.masks_root = Path(images_root), Path(masks_root)
        self.split, self.group_size, self.crop_size = split, group_size, crop_size
        self.hflip, self.seed = hflip, seed
        self.sequences = TRAIN_SEQUENCES if split == "train" else VAL_SEQUENCES
        self.frame_count, self.clips = 0, []
        for sequence in self.sequences:
            expected = [f"{i:06d}.png" for i in range(SEQUENCE_LENGTHS[sequence])]
            for root in (self.images_root, self.masks_root):
                actual = sorted(p.name for p in (root / sequence).glob("*.png"))
                if actual != expected:
                    raise ValueError(f"{root / sequence}: expected {len(expected)} consecutive "
                                     f"frames starting at 000000; found {len(actual)}")
            self.frame_count += len(expected)
            self.clips.extend((sequence, start)
                              for start in range(len(expected) - group_size))
        if not self.clips:
            raise ValueError("No complete clips: group_size exceeds the sequence lengths")

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, index):
        sequence, start = self.clips[index]
        frames, maps = [], []
        for offset in range(self.group_size + 1):
            name = f"{start + offset:06d}.png"
            with Image.open(self.images_root / sequence / name) as image:
                frames.append(np.asarray(image.convert("RGB")))
            with Image.open(self.masks_root / sequence / name) as image:
                ids = np.asarray(image, dtype=np.int64)
            if ids.shape != frames[-1].shape[:2]:
                raise ValueError(f"{sequence}/{name}: RGB and instance-map sizes differ")
            valid = (ids == 0) | ((ids >= 1000) & (ids < 3000)) | (ids == IGNORE_ID)
            maps.append(np.where(valid, ids, IGNORE_ID))
        if any(frame.shape != frames[0].shape for frame in frames):
            raise ValueError(f"{sequence}: frame sizes differ within the clip")
        height, width = maps[0].shape
        size = self.crop_size
        if min(height, width) < size:
            raise ValueError(f"{sequence}: {width}x{height} is smaller than crop_size={size}")
        rng = random.Random(self.seed + index)
        top, left = (height - size) // 2, (width - size) // 2
        if self.split == "train":
            candidates = [set(np.unique(ids[(ids >= 1000) & (ids < 3000)])) for ids in maps]
            common = set.intersection(*candidates)
            choices = sorted(common or set.union(*candidates))
            if choices:
                chosen = rng.choice(choices)
                source = next(ids for ids in maps if np.any(ids == chosen))
                ys, xs = np.nonzero(source == chosen)
                pixel = rng.randrange(len(ys))
                top = rng.randint(max(0, int(ys[pixel]) - size + 1),
                                  min(int(ys[pixel]), height - size))
                left = rng.randint(max(0, int(xs[pixel]) - size + 1),
                                   min(int(xs[pixel]), width - size))
            else:
                top, left = rng.randint(0, height - size), rng.randint(0, width - size)
        frames = np.stack([a[top:top + size, left:left + size] for a in frames])
        maps = np.stack([a[top:top + size, left:left + size] for a in maps])
        if self.split == "train" and self.hflip and rng.random() < 0.5:
            frames, maps = frames[:, :, ::-1], maps[:, :, ::-1]
        return {"frames": torch.from_numpy(frames.copy()).permute(0, 3, 1, 2).float().div_(255),
                "instance_ids": torch.from_numpy(maps.copy()).long(), "sequence": sequence}
