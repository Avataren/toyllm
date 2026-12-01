"""Zero-shot benchmark suite for toyllm checkpoints.

Scores each multiple-choice option by the summed log-probability of its
continuation tokens given the context (the standard "cloze" setup), using the
same per-task prompt formulations, metrics, and context/continuation
tokenization rules as EleutherAI's lm-evaluation-harness — so numbers here are
comparable to published lm-eval zero-shot results for other small models
(GPT-2, Pythia, SmolLM, ...).

Unlike val_loss (which only says how well the model predicts more
FineWeb-Edu) or DPO val_acc (which only says how well it ranks ultrafeedback
pairs), these measure actual capabilities: commonsense (hellaswag, piqa,
winogrande), science QA (arc, sciq, openbookqa), and long-range language
modeling (lambada). Run it on every candidate checkpoint before and after an
intervention to see whether the intervention helped.

    python scripts/eval_bench.py --checkpoint checkpoints_frozen/pretrain_20284.pt
    python scripts/eval_bench.py --checkpoint checkpoints_sft_v2/latest.pt --tasks arc_easy,piqa
    python scripts/eval_bench.py --checkpoint ... --limit 200   # quick smoke test

Full suite takes a few minutes on the 7900 XTX.
"""
import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F
from datasets import load_dataset

# ---------------------------------------------------------------------------
# Tasks. Each yields dicts: {"contexts": [str], "continuations": [str], "gold": int}
# where either contexts or continuations has one entry per choice (the other
# is a single shared string). Formulations mirror lm-evaluation-harness.
# ---------------------------------------------------------------------------


def _hellaswag_preprocess(text: str) -> str:
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def task_hellaswag():
    for doc in load_dataset("Rowan/hellaswag", split="validation"):
        ctx = doc["ctx_a"] + " " + doc["ctx_b"].capitalize()
        yield {
            "contexts": [_hellaswag_preprocess(doc["activity_label"] + ": " + ctx)],
            "continuations": [" " + _hellaswag_preprocess(e) for e in doc["endings"]],
            "gold": int(doc["label"]),
        }


def _arc(config):
    def task():
        for doc in load_dataset("allenai/ai2_arc", config, split="test"):
            yield {
                "contexts": [f"Question: {doc['question']}\nAnswer:"],
                "continuations": [" " + c for c in doc["choices"]["text"]],
                "gold": doc["choices"]["label"].index(doc["answerKey"]),
            }
    return task


def task_piqa():
    # ybisk/piqa is a script-based dataset (unsupported by datasets>=4);
    # baber/piqa is a straight parquet mirror of the same validation split.
    for doc in load_dataset("baber/piqa", split="validation"):
        yield {
            "contexts": [f"Question: {doc['goal']}\nAnswer:"],
            "continuations": [" " + doc["sol1"], " " + doc["sol2"]],
            "gold": int(doc["label"]),
        }


def task_winogrande():
    # "partial evaluation": the two options go into the context, and both are
    # scored on the same shared suffix after the blank.
    for doc in load_dataset("allenai/winogrande", "winogrande_xl", split="validation"):
        idx = doc["sentence"].index("_")
        suffix = doc["sentence"][idx + 1:].strip()
        yield {
            "contexts": [doc["sentence"][:idx] + opt for opt in (doc["option1"], doc["option2"])],
            "continuations": [" " + suffix],
            "gold": {"1": 0, "2": 1}[doc["answer"]],
        }


def task_openbookqa():
    for doc in load_dataset("allenai/openbookqa", "main", split="test"):
        yield {
            "contexts": [doc["question_stem"]],
            "continuations": [" " + c for c in doc["choices"]["text"]],
            "gold": doc["choices"]["label"].index(doc["answerKey"].strip()),
        }


def task_sciq():
    for doc in load_dataset("allenai/sciq", split="test"):
        yield {
            "contexts": [f"{doc['support'].lstrip()}\nQuestion: {doc['question']}\nAnswer:"],
            "continuations": [" " + doc[k] for k in ("distractor1", "distractor2", "distractor3", "correct_answer")],
            "gold": 3,
        }


def task_lambada():
    # Not multiple-choice: one continuation (the final word); scored as
    # accuracy = greedy decoding reproduces it exactly, plus perplexity.
    for doc in load_dataset("EleutherAI/lambada_openai", "en", split="test"):
        ctx, word = doc["text"].rsplit(" ", 1)
        yield {"contexts": [ctx], "continuations": [" " + word], "gold": 0}


TASKS = {
    "hellaswag": (task_hellaswag, ["acc", "acc_norm"]),
    "arc_easy": (_arc("ARC-Easy"), ["acc", "acc_norm"]),
    "arc_challenge": (_arc("ARC-Challenge"), ["acc", "acc_norm"]),
    "piqa": (task_piqa, ["acc", "acc_norm"]),
    "winogrande": (task_winogrande, ["acc"]),
    "openbookqa": (task_openbookqa, ["acc", "acc_norm"]),
    "sciq": (task_sciq, ["acc", "acc_norm"]),
    "lambada": (task_lambada, ["acc", "ppl"]),
}

# The metric each task is usually reported with (used for the summary average).
HEADLINE = {
    "hellaswag": "acc_norm", "arc_easy": "acc", "arc_challenge": "acc_norm", "piqa": "acc_norm",
    "winogrande": "acc", "openbookqa": "acc_norm", "sciq": "acc", "lambada": "acc",
}

# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def encode_pair(encode, context: str, continuation: str):
    """lm-eval's tokenization rule: move trailing context whitespace onto the
    continuation, tokenize context+continuation jointly, and take the
    continuation tokens as whatever follows the context's own tokenization —
    so BPE merges across the boundary match what the model saw in training."""
    n_spaces = len(context) - len(context.rstrip())
    if n_spaces:
        continuation = context[-n_spaces:] + continuation
        context = context[:-n_spaces]
    whole = encode(context + continuation)
    ctx = encode(context)
    cont = whole[len(ctx):]
    if not cont:  # degenerate merge across the boundary; fall back to separate encodes
        cont = encode(continuation)
        whole = ctx + cont
    return whole, len(whole) - len(cont)


@torch.no_grad()
def score_requests(forward, requests, max_len: int, device: str, token_budget: int, desc: str = ""):
    """requests: list of (token_ids, n_ctx). Returns [(sum_logprob, is_greedy)]."""
    order = sorted(range(len(requests)), key=lambda i: -len(requests[i][0]))
    results = [None] * len(requests)
    i = 0
    t0 = time.time()
    while i < len(order):
        longest = min(len(requests[order[i]][0]), max_len + 1)
        bs = max(1, token_budget // longest)
        batch = order[i:i + bs]
        i += len(batch)

        rows, spans = [], []
        for j in batch:
            ids, n_ctx = requests[j]
            n_cont = len(ids) - n_ctx
            ids = ids[-(max_len + 1):]  # left-truncate an overlong context
            # inputs are ids[:-1]; logits at position p predict ids[p+1]
            rows.append(ids[:-1])
            spans.append((len(ids) - 1 - n_cont, ids[-n_cont:]))
        T = max(len(r) for r in rows)
        x = torch.zeros(len(rows), T, dtype=torch.long)
        for r, row in enumerate(rows):
            x[r, :len(row)] = torch.tensor(row)
        x = x.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            logits = forward(x)

        for r, j in enumerate(batch):
            start, cont = spans[r]
            lg = logits[r, start:start + len(cont)].float()
            logp = F.log_softmax(lg, dim=-1)
            tgt = torch.tensor(cont, device=lg.device)
            lp = logp.gather(1, tgt[:, None]).sum().item()
            greedy = bool((lg.argmax(-1) == tgt).all().item())
            results[j] = (lp, greedy)

    if desc:
        print(f"  {desc}: scored {len(requests)} sequences in {time.time() - t0:.1f}s", flush=True)
    return results


def run_task(name, forward, encode, max_len, device, token_budget, limit=None):
    task_fn, metrics = TASKS[name]
    docs = []
    for k, doc in enumerate(task_fn()):
        if limit is not None and k >= limit:
            break
        docs.append(doc)

    requests, index = [], []  # index[d] = list of request ids for doc d's choices
    for doc in docs:
        n = max(len(doc["contexts"]), len(doc["continuations"]))
        ids = []
        for c in range(n):
            ctx = doc["contexts"][c if len(doc["contexts"]) > 1 else 0]
            cont = doc["continuations"][c if len(doc["continuations"]) > 1 else 0]
            requests.append(encode_pair(encode, ctx, cont))
            ids.append(len(requests) - 1)
        index.append(ids)

    scored = score_requests(forward, requests, max_len, device, token_budget, desc=name)

    out = {"n": len(docs)}
    if name == "lambada":
        lps = [scored[ids[0]][0] for ids in index]
        out["acc"] = sum(scored[ids[0]][1] for ids in index) / len(docs)
        out["ppl"] = math.exp(-sum(lps) / len(lps))
        return out

    correct = correct_norm = 0
    for doc, ids in zip(docs, index):
        lps = [scored[r][0] for r in ids]
        correct += int(max(range(len(lps)), key=lambda c: lps[c]) == doc["gold"])
        if "acc_norm" in metrics:
            # lm-eval normalizes by the continuation's character length
            norm = [lp / len(doc["continuations"][c]) for c, lp in enumerate(lps)]
            correct_norm += int(max(range(len(norm)), key=lambda c: norm[c]) == doc["gold"])
    out["acc"] = correct / len(docs)
    if "acc_norm" in metrics:
        out["acc_norm"] = correct_norm / len(docs)
    return out


def run_suite(forward, encode, max_len, device, tasks, token_budget=16384, limit=None):
    results = {}
    for name in tasks:
        results[name] = run_task(name, forward, encode, max_len, device, token_budget, limit)
    return results


def format_results(results: dict, label: str = "") -> str:
    lines = [f"{'task':<15}{'n':>7}  {'acc':>7}  {'acc_norm':>8}  {'ppl':>7}"]
    for name, r in results.items():
        acc = f"{100 * r['acc']:.1f}"
        norm = f"{100 * r['acc_norm']:.1f}" if "acc_norm" in r else "-"
        ppl = f"{r['ppl']:.2f}" if "ppl" in r else "-"
        lines.append(f"{name:<15}{r['n']:>7}  {acc:>7}  {norm:>8}  {ppl:>7}")
    head = [100 * results[t][HEADLINE[t]] for t in results]
    lines.append(f"{'average*':<15}{'':>7}  {sum(head) / len(head):>7.1f}   "
                 f"(*each task's headline metric: {', '.join(f'{t}={HEADLINE[t]}' for t in results)})")
    if label:
        lines.insert(0, label)
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    ap.add_argument("--tasks", default=",".join(TASKS), help=f"comma-separated subset of: {','.join(TASKS)}")
    ap.add_argument("--limit", type=int, default=None, help="max docs per task (for quick runs)")
    ap.add_argument("--token-budget", type=int, default=16384, help="tokens per forward batch")
    ap.add_argument("--out", default=None, help="results JSON path (default: logs/bench/<ckpt_dir>_step<N>.json)")
    args = ap.parse_args()

    from toyllm.checkpoint import load_checkpoint
    from toyllm.model import ToyLLM
    from toyllm.tokenizer import ToyTokenizer

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    unknown = set(tasks) - set(TASKS)
    if unknown:
        ap.error(f"unknown tasks: {sorted(unknown)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    payload = load_checkpoint(args.checkpoint, map_location="cpu")
    model = ToyLLM(payload["model_cfg"])
    model.load_state_dict(payload["model"])
    step = payload["step"]
    del payload
    model.to(device).eval()
    tok = ToyTokenizer(args.tokenizer)

    t0 = time.time()
    results = run_suite(lambda x: model(x)[0], tok.encode, model.cfg.max_seq_len, device, tasks,
                        args.token_budget, args.limit)
    print()
    print(format_results(results, f"{args.checkpoint} (step {step})  [{time.time() - t0:.0f}s]"))

    # default under logs/ (gitignored), never next to the checkpoint —
    # checkpoints_frozen/ in particular must stay read-only.
    ckpt = Path(args.checkpoint)
    out = Path(args.out) if args.out else Path("logs/bench") / f"{ckpt.parent.name}_step{step}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"checkpoint": args.checkpoint, "step": step, "limit": args.limit,
                               "results": results}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
