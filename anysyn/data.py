import os

import numpy as np
import torch
from torch.utils.data import Dataset


class TupleDataset(Dataset):
    """A directory with z.npy (N, M, C, *spatial), observed.npy (N, M) and, for MRI, spacing.npy (N, 3) in mm."""

    def __init__(self, root):
        self.z = np.load(os.path.join(root, "z.npy"), mmap_mode="r")
        self.observed = np.load(os.path.join(root, "observed.npy")).astype(bool)
        path = os.path.join(root, "spacing.npy")
        self.spacing = np.load(path).astype(np.float32) if os.path.exists(path) else None

    def __len__(self):
        return len(self.z)

    def __getitem__(self, i):
        item = {"z": torch.from_numpy(np.array(self.z[i], dtype=np.float32)),
                "observed": torch.from_numpy(self.observed[i])}
        if self.spacing is not None:
            item["spacing"] = torch.from_numpy(self.spacing[i]) * 100  # MAISI takes spacing in mm x 100
        return item
