from pathlib import Path

import numpy as np
import torch


class TokenShardDataset:
    """Memmapped uint16 token stream, nanoGPT-style random-offset sampling."""

    def __init__(self, bin_path: str | Path):
        self.bin_path = Path(bin_path)
        self.data = np.memmap(self.bin_path, dtype=np.uint16, mode="r")

    def __len__(self) -> int:
        return len(self.data)

    def get_batch(self, batch_size: int, seq_len: int, device: str):
        max_start = len(self.data) - seq_len - 1
        ix = torch.randint(0, max_start, (batch_size,))
        x = torch.stack([
            torch.from_numpy(self.data[i : i + seq_len].astype(np.int64)) for i in ix
        ])
        y = torch.stack([
            torch.from_numpy(self.data[i + 1 : i + 1 + seq_len].astype(np.int64)) for i in ix
        ])
        if device.startswith("cuda"):
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        else:
            x, y = x.to(device), y.to(device)
        return x, y
