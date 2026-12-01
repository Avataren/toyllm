import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

from toyllm.sft_data import pack_example
from toyllm.tokenizer import ToyTokenizer

# Each preset yields, per row, a "messages" list of {"role", "content"} dicts.
#
# - smoltalk: purpose-built instruction-chat data for small models.
# - ultrafeedback: the "train_sft"/"test_sft" splits of ultrafeedback_binarized
#   expose the GPT-4-scored *best* response per prompt as a ready-made
#   `messages` column — HuggingFaceH4's own recommended way to get SFT data
#   out of this dataset before reusing it for DPO via "train_prefs" (see
#   prepare_dpo_data.py). Good for pairing SFT + DPO from one data source.
#
# - smol-smoltalk: the SmolLM2 authors' cut of smoltalk for models <1B params
#   (what SmolLM2-360M-Instruct was trained on) — drops the hardest/longest
#   material (e.g. much of the competition math) that full smoltalk is heavy
#   with and a ~500M model mostly learns to imitate the style of.
PRESETS = {
    "smoltalk": dict(hf_name="HuggingFaceTB/smoltalk", hf_config="all",
                      split="train", field="messages"),
    "smol-smoltalk": dict(hf_name="HuggingFaceTB/smol-smoltalk", hf_config=None,
                           split="train", field="messages"),
    "ultrafeedback": dict(hf_name="HuggingFaceH4/ultrafeedback_binarized", hf_config=None,
                           split="train_sft", field="messages"),
}


def main():
    ap = argparse.ArgumentParser(description=(
        "Tokenize a chat-format dataset into fixed-length (x, y) SFT examples "
        "for scripts/train_sft.py. y uses -1 (ToyLLM's ignore_index) on every "
        "non-assistant token, so loss is only computed on the model's own turns."
    ))
    ap.add_argument("--dataset", choices=sorted(PRESETS), default="smoltalk")
    ap.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--max-examples", type=int, default=50_000,
                     help="train examples to pack (toy-scale default; raise once the pipeline works)")
    ap.add_argument("--val-examples", type=int, default=1_000)
    ap.add_argument("--out-dir", default=None, help="default: data/sft_<dataset>")
    args = ap.parse_args()

    preset = PRESETS[args.dataset]
    out_dir = Path(args.out_dir or f"data/sft_{args.dataset}")
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = ToyTokenizer(args.tokenizer)
    ds = load_dataset(preset["hf_name"], name=preset["hf_config"], split=preset["split"], streaming=True)

    total_needed = args.max_examples + args.val_examples
    xs, ys = [], []
    skipped = 0
    for ex in tqdm(ds, total=total_needed, desc=f"packing {args.dataset}"):
        messages = ex[preset["field"]]
        packed = pack_example(tok, messages, args.seq_len)
        if packed is None:
            skipped += 1
            continue
        x, y = packed
        xs.append(x)
        ys.append(y)
        if len(xs) >= total_needed:
            break

    if len(xs) < total_needed:
        print(f"warning: dataset exhausted early, only packed {len(xs)}/{total_needed} examples")
    print(f"packed {len(xs)} examples ({skipped} skipped: nothing trainable left after truncation)")

    x_arr = np.stack(xs)
    y_arr = np.stack(ys)

    n_val = min(args.val_examples, len(x_arr) - 1)
    train_x, train_y = x_arr[:-n_val], y_arr[:-n_val]
    val_x, val_y = x_arr[-n_val:], y_arr[-n_val:]

    np.save(out_dir / "train_x.npy", train_x)
    np.save(out_dir / "train_y.npy", train_y)
    np.save(out_dir / "val_x.npy", val_x)
    np.save(out_dir / "val_y.npy", val_y)

    print(f"saved to {out_dir}/: {len(train_x)} train / {len(val_x)} val examples, seq_len={args.seq_len}")
    print(f"next: python scripts/train_sft.py --data-dir {out_dir} --seq-len {args.seq_len}")


if __name__ == "__main__":
    main()
