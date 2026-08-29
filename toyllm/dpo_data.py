from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


class DPODataset:
    """Packed preference pairs for DPO (as produced by
    scripts/prepare_dpo_data.py). Each row is a (chosen, rejected) pair that
    shares the same prompt; chosen_x/rejected_x are (N, seq_len) token arrays
    and chosen_y/rejected_y are (N, seq_len) targets with -1 (ToyLLM's
    ignore_index) on every non-assistant token — reusing the exact same
    packing as SFTDataset, via toyllm.sft_data.pack_example, applied once to
    the chosen response and once to the rejected one."""

    def __init__(self, data_dir: str | Path, split: str):
        data_dir = Path(data_dir)
        self.chosen_x = np.load(data_dir / f"{split}_chosen_x.npy", mmap_mode="r")
        self.chosen_y = np.load(data_dir / f"{split}_chosen_y.npy", mmap_mode="r")
        self.rejected_x = np.load(data_dir / f"{split}_rejected_x.npy", mmap_mode="r")
        self.rejected_y = np.load(data_dir / f"{split}_rejected_y.npy", mmap_mode="r")
        shapes = {self.chosen_x.shape, self.chosen_y.shape, self.rejected_x.shape, self.rejected_y.shape}
        assert len(shapes) == 1, f"chosen/rejected shape mismatch: {shapes}"
        self.seq_len = self.chosen_x.shape[1]

    def __len__(self) -> int:
        return self.chosen_x.shape[0]

    def get_batch(self, batch_size: int, seq_len: int, device: str):
        assert seq_len == self.seq_len, (
            f"DPODataset was packed at seq_len={self.seq_len}, got {seq_len} — "
            f"pass --seq-len {self.seq_len} to match the prepared data."
        )
        ix = np.random.randint(0, len(self), size=batch_size)

        def to_device(arr):
            t = torch.from_numpy(arr[ix].astype(np.int64))
            if device.startswith("cuda"):
                return t.pin_memory().to(device, non_blocking=True)
            return t.to(device)

        return to_device(self.chosen_x), to_device(self.chosen_y), to_device(self.rejected_x), to_device(self.rejected_y)


def sequence_logprobs(model, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Sum of per-token log-probs of the target sequence y under model(x),
    restricted to positions where y != -1 (ToyLLM's ignore_index) — i.e. the
    assistant-response tokens packed by pack_example. Returns one scalar
    log-prob per row, shape (B,)."""
    logits, _ = model(x)
    logp = F.log_softmax(logits.float(), dim=-1)
    mask = y != -1
    y_safe = y.clamp(min=0)
    token_logp = torch.gather(logp, 2, y_safe.unsqueeze(-1)).squeeze(-1)
    return (token_logp * mask).sum(dim=1)
