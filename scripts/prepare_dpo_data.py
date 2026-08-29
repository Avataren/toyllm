import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

from toyllm.sft_data import pack_example
from toyllm.tokenizer import ToyTokenizer

# "chosen"/"rejected" are each a full messages list (prompt turns + one final
# assistant turn) sharing the same prompt, GPT-4-scored. "train_prefs" is
# HuggingFaceH4's recommended split for preference optimization — pairs with
# the "train_sft" split used in prepare_sft_data.py's ultrafeedback preset.
PRESETS = {
    "ultrafeedback": dict(hf_name="HuggingFaceH4/ultrafeedback_binarized", hf_config=None,
                           split="train_prefs"),
}


def main():
    ap = argparse.ArgumentParser(description=(
        "Tokenize a chosen/rejected preference dataset into fixed-length packed "
        "pairs for scripts/train_dpo.py. Each side is packed with the same "
        "chat-template + -1 masking as prepare_sft_data.py, so only the "
        "differing assistant response contributes to the DPO loss."
    ))
    ap.add_argument("--dataset", choices=sorted(PRESETS), default="ultrafeedback")
    ap.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--max-examples", type=int, default=20_000,
                     help="toy-scale default; raise once the pipeline works")
    ap.add_argument("--val-examples", type=int, default=500)
    ap.add_argument("--out-dir", default=None, help="default: data/dpo_<dataset>")
    args = ap.parse_args()

    preset = PRESETS[args.dataset]
    out_dir = Path(args.out_dir or f"data/dpo_{args.dataset}")
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = ToyTokenizer(args.tokenizer)
    ds = load_dataset(preset["hf_name"], name=preset["hf_config"], split=preset["split"], streaming=True)

    total_needed = args.max_examples + args.val_examples
    chosen_x, chosen_y, rejected_x, rejected_y = [], [], [], []
    skipped = 0
    for ex in tqdm(ds, total=total_needed, desc=f"packing {args.dataset} (dpo)"):
        c = pack_example(tok, ex["chosen"], args.seq_len)
        r = pack_example(tok, ex["rejected"], args.seq_len)
        if c is None or r is None:
            skipped += 1
            continue
        cx, cy = c
        rx, ry = r
        chosen_x.append(cx)
        chosen_y.append(cy)
        rejected_x.append(rx)
        rejected_y.append(ry)
        if len(chosen_x) >= total_needed:
            break

    if len(chosen_x) < total_needed:
        print(f"warning: dataset exhausted early, only packed {len(chosen_x)}/{total_needed} pairs")
    print(f"packed {len(chosen_x)} pairs ({skipped} skipped: nothing trainable in chosen or rejected)")

    arrays = {
        "chosen_x": np.stack(chosen_x), "chosen_y": np.stack(chosen_y),
        "rejected_x": np.stack(rejected_x), "rejected_y": np.stack(rejected_y),
    }

    n_val = min(args.val_examples, len(arrays["chosen_x"]) - 1)
    for name, arr in arrays.items():
        np.save(out_dir / f"train_{name}.npy", arr[:-n_val])
        np.save(out_dir / f"val_{name}.npy", arr[-n_val:])

    n_train = len(arrays["chosen_x"]) - n_val
    print(f"saved to {out_dir}/: {n_train} train / {n_val} val pairs, seq_len={args.seq_len}")
    print(f"next: python scripts/train_dpo.py --data-dir {out_dir} --seq-len {args.seq_len}")


if __name__ == "__main__":
    main()
