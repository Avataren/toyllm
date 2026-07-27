import re
from pathlib import Path

import torch


def save_checkpoint(ckpt_dir: str | Path, step: int, model, optimizer, extra: dict | None = None,
                     milestone: bool = False):
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "model_cfg": model.cfg,
    }
    if extra:
        payload.update(extra)

    name = f"milestone_{step}.pt" if milestone else f"ckpt_{step}.pt"
    path = ckpt_dir / name
    tmp = ckpt_dir / f"{name}.tmp"
    torch.save(payload, tmp)
    tmp.replace(path)

    # latest.pt is a hardlink to the named file, not a separate copy —
    # halves checkpoint write time/space since they'd otherwise be byte-identical.
    latest = ckpt_dir / "latest.pt"
    latest_tmp = ckpt_dir / "latest.pt.tmp"
    latest_tmp.unlink(missing_ok=True)
    latest_tmp.hardlink_to(path)
    latest_tmp.replace(latest)

    return path


def prune_checkpoints(ckpt_dir: str | Path, keep_last_k: int):
    ckpt_dir = Path(ckpt_dir)
    ckpts = []
    for p in ckpt_dir.glob("ckpt_*.pt"):
        m = re.match(r"ckpt_(\d+)\.pt", p.name)
        if m:
            ckpts.append((int(m.group(1)), p))
    ckpts.sort(key=lambda t: t[0])
    for _, p in ckpts[:-keep_last_k] if keep_last_k > 0 else []:
        p.unlink(missing_ok=True)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> dict:
    return torch.load(path, map_location=map_location, weights_only=False)
