"""GRPO on short-answer trivia: make the chat model answer correctly more
reliably on questions it already half-knows.

Each step: sample --group-size answers to each of --prompts-per-step
questions (temperature 1), reward each answer 1/0 with toyllm/trivia.py's
checker, and push up the log-probability of answers that beat their group's
average and down those below it (advantage = reward - group mean, without
GRPO's division by the group's std: "Dr. GRPO", which avoids over-weighting
nearly-solved and nearly-hopeless questions). A per-token KL penalty
(k3 estimator, weight --beta) toward the frozen starting model limits drift
in everything trivia doesn't exercise.

One gradient step per batch of fresh samples, so training is fully
on-policy: the PPO probability ratio is exactly 1 and needs no clipping.

Evaluates greedy accuracy every --eval-interval steps on data/grpo_trivia:
heldout.jsonl (half-known questions never trained on: does sharpening
generalize?) and val.jsonl (unfiltered TriviaQA validation: overall effect).
Saves model weights only (~2GB, no optimizer state) to --out-dir.

  python scripts/prepare_grpo_data.py --checkpoint checkpoints_sft_smol/milestone_6249.pt
  python scripts/train_grpo.py
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")  # see prepare_grpo_data.py

import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from toyllm.checkpoint import load_checkpoint
from toyllm.model import ToyLLM
from toyllm.rollout import sample
from toyllm.tokenizer import ToyTokenizer
from toyllm.trivia import answer_text, hedges, is_correct, prompt_ids, reward


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def load_model(path, device):
    payload = load_checkpoint(path, map_location="cpu")
    model = ToyLLM(payload["model_cfg"])
    model.load_state_dict(payload["model"])
    del payload
    return model.to(device)


def completion_logprobs(model, prompts, completions, device):
    """Log-prob of every completion token under model, as (B, L) plus a mask
    of which entries are completion tokens. Sequences are right-padded, so
    causal attention never lets a real token see padding."""
    seqs = [p + c for p, c in zip(prompts, completions)]
    B, L = len(seqs), max(len(s) for s in seqs) - 1
    x = torch.zeros((B, L), dtype=torch.long)
    y = torch.full((B, L), -1, dtype=torch.long)
    for i, (p, c) in enumerate(zip(prompts, completions)):
        s = p + c
        x[i, :len(s) - 1] = torch.tensor(s[:-1])
        y[i, len(p) - 1:len(s) - 1] = torch.tensor(c)  # position j predicts s[j+1]
    x, y = x.to(device), y.to(device)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits, _ = model(x)
    logp = -F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1),
                            ignore_index=-1, reduction="none").view(B, L)
    return logp, y != -1


@torch.no_grad()
def evaluate(model, tok, items, max_new, batch=512):
    """Greedy answers. acc = the training reward (finished, no hedging,
    correct); acc_lenient = the right answer appears at all."""
    n = len(items)
    tot = dict(acc=0.0, acc_lenient=0.0, hedge=0.0, terminated=0.0, len=0.0)
    examples = []
    for b in range(0, n, batch):
        chunk = items[b:b + batch]
        res = sample(model, [prompt_ids(tok, it["question"]) for it in chunk], max_new,
                     temperature=0, eos_id=tok.eos_id)
        for it, (c, term) in zip(chunk, res):
            text = answer_text(tok, c)
            tot["acc"] += reward(text, term, it["aliases"])
            tot["acc_lenient"] += is_correct(text, it["aliases"])
            tot["hedge"] += hedges(text)
            tot["terminated"] += term
            tot["len"] += len(c)
            if len(examples) < 4:
                examples.append((it["question"], it["answer"], text))
    return {k: v / n for k, v in tot.items()}, examples


def save(model, step, path):
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "model_cfg": model.cfg, "step": step}, tmp)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--init", default="checkpoints_sft_smol/milestone_6249.pt", help="starting chat model (read-only)")
    ap.add_argument("--data-dir", default="data/grpo_trivia")
    ap.add_argument("--out-dir", default="checkpoints_grpo")
    ap.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--prompts-per-step", type=int, default=64)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--warmup-steps", type=int, default=10)
    ap.add_argument("--beta", type=float, default=0.04, help="KL penalty weight toward the starting model")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--micro-batch", type=int, default=32, help="sequences per forward/backward")
    ap.add_argument("--eval-interval", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = "cuda"
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = ToyTokenizer(args.tokenizer)
    data_dir = Path(args.data_dir)
    train = load_jsonl(data_dir / "train.jsonl")
    evals = {name: load_jsonl(data_dir / f"{name}.jsonl") for name in ["heldout", "val"]}
    print(f"train {len(train)} questions | " + " | ".join(f"{k} {len(v)}" for k, v in evals.items()))

    policy = load_model(args.init, device)
    ref = load_model(args.init, device).eval().requires_grad_(False)
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
    print(f"GRPO config: {vars(args)}", flush=True)

    tb = SummaryWriter(log_dir=str(out_dir / "tb"))
    log_f = open(out_dir / "train_log.jsonl", "a")

    def run_eval(step):
        t0 = time.time()
        rec = {"step": step}
        for name, items in evals.items():
            m, examples = evaluate(policy, tok, items, args.max_new_tokens)
            for k, v in m.items():
                rec[f"{name}/{k}"] = v
                tb.add_scalar(f"eval_{name}/{k}", v, step)
            print(f"  [eval {name}] step {step}: acc {m['acc']:.3f} (lenient {m['acc_lenient']:.3f}) "
                  f"hedge {m['hedge']:.3f} finished {m['terminated']:.3f} len {m['len']:.1f}", flush=True)
            if name == "heldout":
                for q, a, text in examples[:3]:
                    print(f"     Q: {q[:80]}\n     gold: {a} | model: {text[:100]!r}")
        print(f"  [eval] {time.time() - t0:.0f}s", flush=True)
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()

    run_eval(0)

    order, pos = list(range(len(train))), len(train)
    G, P = args.group_size, args.prompts_per_step
    for step in range(1, args.steps + 1):
        t0 = time.time()
        lr = args.lr * min(1.0, step / max(1, args.warmup_steps))
        for g in opt.param_groups:
            g["lr"] = lr

        if pos + P > len(order):
            rng.shuffle(order)
            pos = 0
        batch = [train[i] for i in order[pos:pos + P]]
        pos += P

        prompts = [prompt_ids(tok, it["question"]) for it in batch for _ in range(G)]
        res = sample(policy, prompts, args.max_new_tokens, temperature=args.temperature, eos_id=tok.eos_id)
        comps = [c for c, _ in res]
        texts = [answer_text(tok, c) for c in comps]
        rewards = torch.tensor([reward(t, term, batch[i // G]["aliases"])
                                for i, (t, (_, term)) in enumerate(zip(texts, res))]).view(P, G)
        adv = (rewards - rewards.mean(dim=1, keepdim=True)).view(-1)
        t_roll = time.time() - t0

        policy.train()
        opt.zero_grad(set_to_none=True)
        n_tok = sum(len(c) for c in comps)
        kl_sum = 0.0
        for mb in range(0, P * G, args.micro_batch):
            sl = slice(mb, mb + args.micro_batch)
            logp, mask = completion_logprobs(policy, prompts[sl], comps[sl], device)
            with torch.no_grad():
                ref_logp, _ = completion_logprobs(ref, prompts[sl], comps[sl], device)
            d = ref_logp - logp
            kl = torch.exp(d) - d - 1  # k3: unbiased, always >= 0
            a = adv[sl].to(device)[:, None]
            loss = ((-a * logp + args.beta * kl) * mask).sum() / n_tok
            loss.backward()
            kl_sum += (kl.detach() * mask).sum().item()
        grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0).item()
        opt.step()

        group_sum = rewards.sum(dim=1)
        rec = {
            "step": step, "lr": lr,
            "reward": rewards.mean().item(),
            "frac_groups_with_signal": ((group_sum > 0) & (group_sum < G)).float().mean().item(),
            "hedge": sum(map(hedges, texts)) / len(texts),
            "terminated": sum(t for _, t in res) / len(res),
            "len": n_tok / len(comps),
            "kl": kl_sum / n_tok,
            "grad_norm": grad_norm,
            "sec_rollout": t_roll, "sec_step": time.time() - t0,
        }
        for k, v in rec.items():
            if k != "step":
                tb.add_scalar(f"train/{k}", v, step)
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        if step % 5 == 0 or step == 1:
            print(f"step {step:4d} | reward {rec['reward']:.3f} | signal {rec['frac_groups_with_signal']:.2f} | "
                  f"hedge {rec['hedge']:.3f} | finished {rec['terminated']:.2f} | len {rec['len']:.1f} | "
                  f"kl {rec['kl']:.4f} | grad_norm {grad_norm:.2f} | lr {lr:.1e} | {rec['sec_step']:.1f}s/step",
                  flush=True)

        if step % args.eval_interval == 0 or step == args.steps:
            run_eval(step)
            save(policy, step, out_dir / "latest.pt")

    save(policy, args.steps, out_dir / "final.pt")
    print(f"saved {out_dir / 'final.pt'}")


if __name__ == "__main__":
    main()
