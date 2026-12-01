"""Build the GRPO trivia sets: sample the chat model on TriviaQA questions
and keep the ones it answers right only *some* of the time.

GRPO learns from differences within a group of answers to the same
question: if all 8 are wrong (or all right), every answer's advantage is 0
and the question teaches nothing. So each candidate question gets
--samples answers at temperature 1, and the split is by how many were right:

  train.jsonl    1..k-1 right, minus the held-out slice  (what GRPO trains on)
  heldout.jsonl  1..k-1 right, never trained on    (does sharpening generalize?)
  known.jsonl    k/k right                         (does RL break what it knew?)
  val.jsonl      unfiltered TriviaQA validation    (unbiased overall accuracy)

Questions that give their own answer away (an alias appears in the question)
are dropped, as are any resembling a question in --exclude-file, so an
existing quiz stays a fair held-out test.

  python scripts/prepare_grpo_data.py --checkpoint checkpoints_sft_smol/milestone_6249.pt
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# rollout.py's masked attention needs AMD's flash/mem-efficient SDPA kernels
# (still flagged experimental in ROCm builds), else it falls back to the
# ~2x slower math kernel.
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import torch
from datasets import load_dataset

from toyllm.checkpoint import load_checkpoint
from toyllm.model import ToyLLM
from toyllm.rollout import sample
from toyllm.tokenizer import ToyTokenizer
from toyllm.trivia import answer_text, hedges, is_correct, normalize, prompt_ids, usable_aliases

STOP = set("what which who whom whose where when why how is was are were do does did of in on at to for "
           "by with from and as that this it its be name called known".split())


def content_words(q: str) -> set[str]:
    return set(normalize(q).split()) - STOP


def load_questions(split, n, rng, tok, exclude):
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split=split)
    order = list(range(len(ds)))
    rng.shuffle(order)
    out, dropped = [], {"answer_in_question": 0, "no_alias": 0, "too_long": 0, "like_excluded": 0}
    for i in order:
        if len(out) >= n:
            break
        ex = ds[i]
        q = ex["question"].strip()
        aliases = usable_aliases([ex["answer"]["value"], *ex["answer"]["aliases"]])
        if not aliases:
            dropped["no_alias"] += 1
            continue
        if is_correct(q, aliases):
            dropped["answer_in_question"] += 1
            continue
        if len(prompt_ids(tok, q)) > 120:
            dropped["too_long"] += 1
            continue
        cw = content_words(q)
        if any(len(cw & e) / max(1, len(cw | e)) >= 0.5 for e in exclude):
            dropped["like_excluded"] += 1
            continue
        out.append({"id": ex["question_id"], "question": q, "answer": ex["answer"]["value"], "aliases": aliases})
    print(f"{split}: kept {len(out)}, dropped {dropped}", flush=True)
    return out


def score(model, tok, items, k, max_new, batch_questions):
    t0 = time.time()
    for b in range(0, len(items), batch_questions):
        chunk = items[b:b + batch_questions]
        prompts = [prompt_ids(tok, it["question"]) for it in chunk for _ in range(k)]
        res = sample(model, prompts, max_new, temperature=1.0, eos_id=tok.eos_id)
        for j, it in enumerate(chunk):
            group = res[j * k:(j + 1) * k]
            texts = [answer_text(tok, c) for c, _ in group]
            terms = [t for _, t in group]
            it["n_correct"] = sum(t and not hedges(x) and is_correct(x, it["aliases"]) for x, t in zip(texts, terms))
            it["n_terminated"] = sum(terms)
            it["n_hedged"] = sum(hedges(x) for x in texts)
            it["example"] = next((x for x, t in zip(texts, terms) if t and is_correct(x, it["aliases"])), texts[0])
        done = min(b + batch_questions, len(items))
        if (b // batch_questions) % 20 == 0 or done == len(items):
            print(f"  scored {done}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    ap.add_argument("--out-dir", default="data/grpo_trivia")
    ap.add_argument("--pool", type=int, default=40_000, help="TriviaQA train questions to score")
    ap.add_argument("--val", type=int, default=1_500, help="TriviaQA validation questions for unbiased eval")
    ap.add_argument("--heldout", type=int, default=400)
    ap.add_argument("--known", type=int, default=200)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--exclude-file", default=None, help="questions (one per line) to keep out of every split")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    tok = ToyTokenizer(args.tokenizer)
    exclude = []
    if args.exclude_file:
        exclude = [content_words(l) for l in Path(args.exclude_file).read_text().splitlines() if l.strip()]

    payload = load_checkpoint(args.checkpoint, map_location="cpu")
    model = ToyLLM(payload["model_cfg"]).cuda()
    model.load_state_dict(payload["model"])
    del payload

    pool = load_questions("train", args.pool, rng, tok, exclude)
    val = load_questions("validation", args.val, rng, tok, exclude)
    batch_q = 512 // args.samples
    print("scoring pool", flush=True)
    score(model, tok, pool, args.samples, args.max_new_tokens, batch_q)
    print("scoring val", flush=True)
    score(model, tok, val, args.samples, args.max_new_tokens, batch_q)

    k = args.samples
    latent = [it for it in pool if 0 < it["n_correct"] < k]
    known = [it for it in pool if it["n_correct"] == k]
    rng.shuffle(latent)
    rng.shuffle(known)
    splits = {"heldout": latent[:args.heldout], "train": latent[args.heldout:],
              "known": known[:args.known], "val": val}

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        with open(out / f"{name}.jsonl", "w") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")

    hist = [sum(it["n_correct"] == c for it in pool) for c in range(k + 1)]
    n_samp = len(pool) * k
    stats = {
        "checkpoint": args.checkpoint, "samples": k, "max_new_tokens": args.max_new_tokens,
        "pool": len(pool), "pool_hist_n_correct": hist,
        "pool_sample_accuracy": sum(it["n_correct"] for it in pool) / n_samp,
        "pool_terminated_rate": sum(it["n_terminated"] for it in pool) / n_samp,
        "pool_hedge_rate": sum(it["n_hedged"] for it in pool) / n_samp,
        "val_sample_accuracy": sum(it["n_correct"] for it in val) / (len(val) * k),
        "sizes": {n: len(v) for n, v in splits.items()},
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
