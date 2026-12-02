"""Official DermaMNIST splits; randomized transforms apply only to training images."""
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, get_worker_info
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parent


def default_data(root):
    official = root.parent / "assignment5-data" / "dermamnist_28.npz"
    sibling = root.parent.parent / "assignment5-data" / official.name
    return sibling if not official.is_file() and sibling.is_file() else official


DATA = default_data(ROOT)
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
MEAN = (0.7631, 0.5381, 0.5614)
STD = (0.1366, 0.1543, 0.1692)


def split_arrays(path, split):
    with np.load(path, allow_pickle=False) as d:
        return d[split + "_images"], d[split + "_labels"].ravel().astype(np.int64)


def mask_input(x, mode):
    # Zero means training-set channel mean, consistently for train, val, test.
    if mode == "full":
        return x
    if mode == "border":
        x[..., 4:24, 4:24] = 0
    elif mode == "center":
        center = x[..., 4:24, 4:24].clone()
        x.zero_()
        x[..., 4:24, 4:24] = center
    else:
        raise ValueError(mode)
    return x


def tensors(path, split, mean=MEAN, std=STD, mask="full"):
    images, labels = split_arrays(path, split)
    x = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous().float().div_(255)
    x.sub_(torch.tensor(mean)[None, :, None, None]).div_(torch.tensor(std)[None, :, None, None])
    return mask_input(x, mask), torch.from_numpy(labels)


class TrainingSet(Dataset):
    def __init__(self, path, fraction, mask):
        self.images, self.labels = split_arrays(path, "train")
        if fraction != 1:
            ids = np.random.default_rng(0).permutation(len(self.labels))[:int(len(self.labels)*fraction)]
            self.images, self.labels = self.images[ids], self.labels[ids]
        self.mask = mask
        self.epoch_seed = None
        self.transform = T.Compose([T.RandomResizedCrop(28, scale=(0.7, 1.), antialias=True),
                                    T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                                    T.ColorJitter(.1, .1, .1, .02), T.ToTensor(), T.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, key):
        base, index = key
        if base != self.epoch_seed:
            seed = base + get_worker_info().id
            torch.manual_seed(seed)
            random.seed(seed)
            self.epoch_seed = base
        x = self.transform(Image.fromarray(self.images[index]))
        return mask_input(x, self.mask), int(self.labels[index])


def next_seed():
    return int(torch.empty((), dtype=torch.int64).random_())


class EpochBatches:
    """Mirror DataLoader base_seed and RandomSampler seed draws, reusing Windows workers."""
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n // 128

    def __iter__(self):
        base, shuffle = next_seed(), next_seed()
        g = torch.Generator().manual_seed(shuffle)
        ids = torch.randperm(self.n, generator=g).tolist()
        for i in range(0, len(self)*128, 128):
            yield [(base, j) for j in ids[i:i+128]]


def train_loader(path, fraction, mask):
    dataset = TrainingSet(path, fraction, mask)
    return DataLoader(dataset, batch_sampler=EpochBatches(len(dataset)), num_workers=4,
                      persistent_workers=True, pin_memory=torch.cuda.is_available(),
                      generator=torch.Generator().manual_seed(0))
