import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets import load_dataset
from tokenizers import Tokenizer, decoders, pre_tokenizers, processors, trainers
from tokenizers.models import BPE


def text_iterator(dataset_name: str, dataset_config: str, target_chars: int):
    ds = load_dataset(dataset_name, name=dataset_config, split="train", streaming=True)
    total_chars = 0
    for ex in ds:
        text = ex["text"]
        total_chars += len(text)
        yield text
        if total_chars >= target_chars:
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    ap.add_argument("--dataset-config", default="sample-10BT")
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--target-chars", type=int, default=int(1.5e9),
                     help="approx characters to train tokenizer on (~1.5GB text)")
    ap.add_argument("--out", default="data/tokenizer/tokenizer.json")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer(BPE(unk_token=None, byte_fallback=True))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    print(f"streaming ~{args.target_chars/1e9:.2f}GB of text from {args.dataset}/{args.dataset_config} ...")
    it = text_iterator(args.dataset, args.dataset_config, args.target_chars)
    tokenizer.train_from_iterator(it, trainer=trainer)

    tokenizer.save(str(out_path))
    print(f"saved tokenizer to {out_path}")
    print(f"vocab size: {tokenizer.get_vocab_size()}")

    # sanity check round-trip
    sample = "The quick brown fox jumps over the lazy dog. 1234567890!"
    ids = tokenizer.encode(sample).ids
    back = tokenizer.decode(ids)
    print(f"sanity check: {sample!r} -> {len(ids)} tokens -> {back!r}")
    assert back == sample, "round-trip mismatch"


if __name__ == "__main__":
    main()
