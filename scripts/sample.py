import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from toyllm.checkpoint import load_checkpoint
from toyllm.model import ToyLLM
from toyllm.tokenizer import ToyTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/latest.pt")
    ap.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    ap.add_argument("--prompt", default="The")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    payload = load_checkpoint(args.checkpoint, map_location=device)
    mcfg = payload["model_cfg"]

    model = ToyLLM(mcfg).to(device)
    model.load_state_dict(payload["model"])
    model.eval()

    print(f"loaded checkpoint from step {payload['step']}")

    tok = ToyTokenizer(args.tokenizer)
    ids = torch.tensor([tok.encode(args.prompt)], dtype=torch.long, device=device)

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = model.generate(
            ids, max_new_tokens=args.max_new_tokens,
            temperature=args.temperature, top_k=args.top_k, eos_id=tok.eos_id,
            repetition_penalty=args.repetition_penalty,
        )
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
