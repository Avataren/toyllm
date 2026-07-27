import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

from toyllm.tokenizer import ToyTokenizer


def load_state(state_path: Path) -> dict:
    if state_path.exists():
        return json.loads(state_path.read_text())
    return {"examples_consumed": 0, "val_tokens_written": 0, "train_tokens_written": 0}


def save_state(state_path: Path, state: dict):
    state_path.write_text(json.dumps(state, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    ap.add_argument("--dataset-config", default="sample-10BT")
    ap.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--val-tokens", type=int, default=20_000_000)
    ap.add_argument("--train-tokens", type=int, default=4_000_000_000)
    ap.add_argument("--batch-docs", type=int, default=1000)
    ap.add_argument("--state-file", default="prepare_state.json",
                     help="Separate state files let multiple data sources append to the same "
                          "train.bin/val.bin without their resume-tracking colliding.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.bin"
    val_path = out_dir / "val.bin"
    state_path = out_dir / args.state_file

    tok = ToyTokenizer(args.tokenizer)
    eos = tok.eos_id

    state = load_state(state_path)
    print(f"resuming from state: {state}")

    ds = load_dataset(args.dataset, name=args.dataset_config, split="train", streaming=True)
    if state["examples_consumed"] > 0:
        ds = ds.skip(state["examples_consumed"])
    it = iter(ds)

    target_val = args.val_tokens
    target_train = args.train_tokens

    val_f = open(val_path, "ab")
    train_f = open(train_path, "ab")

    examples_consumed = state["examples_consumed"]
    val_written = state["val_tokens_written"]
    train_written = state["train_tokens_written"]

    pbar = tqdm(total=target_train, initial=train_written, unit="tok", desc="train tokens")
    try:
        buffer_texts = []

        def flush_buffer():
            nonlocal val_written, train_written, examples_consumed
            if not buffer_texts:
                return
            token_lists = tok.encode_batch(buffer_texts)
            buffer_texts.clear()
            for ids in token_lists:
                ids.append(eos)
                arr = np.array(ids, dtype=np.uint16)
                if val_written < target_val:
                    take = min(len(arr), target_val - val_written)
                    val_f.write(arr[:take].tobytes())
                    val_written += take
                    arr = arr[take:]
                if len(arr) and train_written < target_train:
                    take = min(len(arr), target_train - train_written)
                    train_f.write(arr[:take].tobytes())
                    train_written += take
                    pbar.update(take)
                examples_consumed += 1

        for ex in it:
            buffer_texts.append(ex["text"])
            if len(buffer_texts) >= args.batch_docs:
                flush_buffer()
                save_state(state_path, {
                    "examples_consumed": examples_consumed,
                    "val_tokens_written": val_written,
                    "train_tokens_written": train_written,
                })
                if train_written >= target_train:
                    break
        flush_buffer()
    finally:
        val_f.close()
        train_f.close()
        pbar.close()
        save_state(state_path, {
            "examples_consumed": examples_consumed,
            "val_tokens_written": val_written,
            "train_tokens_written": train_written,
        })

    print(f"done. train tokens: {train_written:,}  val tokens: {val_written:,}  "
          f"examples consumed: {examples_consumed:,}")


if __name__ == "__main__":
    main()
