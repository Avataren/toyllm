# toyllm

Pretraining a ~0.5B-param decoder-only transformer from scratch on a single
AMD Radeon RX 7900 XTX (24GB), using FineWeb-Edu. Target: ~10B tokens
(roughly this model's Chinchilla-optimal token count), run in manual
start/stop sessions rather than 24/7, since it's a personal machine.

**Status:** pretraining finished at step 20284 (~10B tokens). That
checkpoint is frozen at `checkpoints_frozen/pretrain_20284.pt` (read-only,
sha256-verified copy of `checkpoints/milestone_20284.pt`) so later
experiments — SFT, DPO, or anything else — always have an untouched base to
restart from. Post-training (SFT, then DPO) works mechanically but hasn't
produced a reliable assistant, and [benchmarking](#evaluation) shows why:
the bottleneck is the base model's knowledge, which post-training can't
add. [Mid-training](#mid-training-continued-pretraining) on a
knowledge-dense mixture didn't change that (benchmark average 48.0 → 48.2).

The current chat model is `checkpoints_grpo/final.pt`: the mid-trained model,
chat-tuned on smol-smoltalk, then trained with
[GRPO on trivia](#rl-grpo-on-trivia). GRPO didn't add knowledge either, but
it is the first post-training step that raised accuracy. The model now
gives answers it only half-knew much more reliably: held-out trivia
accuracy went from 27% to 50%.

## Setup

```
~/.local/bin/python3.12 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/rocm6.4
pip install datasets tokenizers numpy tqdm tensorboard
```

Verified: torch 2.9.1+rocm6.4 on gfx1100 (RX 7900 XTX), bf16 matmul ~44 TFLOPS,
SDPA flash/memory-efficient backends work with
`TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` (every script that runs the
model sets this automatically). Note: `expandable_segments` (a common CUDA OOM-fragmentation
mitigation) is not supported on this ROCm build, so it isn't used.

## Pipeline

1. `python scripts/prepare_tokenizer.py` — trains a 32k-vocab byte-level BPE
   tokenizer on a sample of FineWeb-Edu, saves to `data/tokenizer/`.
2. `python scripts/prepare_data.py --train-tokens N --val-tokens M` —
   streams FineWeb-Edu, tokenizes, packs into `data/train.bin` / `data/val.bin`
   (uint16 memmap). Resumable: re-running with a larger `--train-tokens`
   continues from where it left off (tracked in `data/prepare_state.json`).
3. `python scripts/estimate_params.py [--n-layers N --hidden-size H ...]` —
   sanity-check a model config's param count before committing to a run.
4. `python scripts/train.py [--resume] [overrides...]` — main training loop.
5. `python scripts/sample.py --checkpoint checkpoints/latest.pt --prompt "..."`
   — generate text from a checkpoint.

Post-pretraining (see [Post-training: SFT and DPO](#post-training-sft-and-dpo)
for details):

6. `python scripts/prepare_sft_data.py --dataset smoltalk` (or
   `smol-smoltalk`) — pack chat data into fixed-length SFT examples.
7. `python scripts/train_sft.py` — instruction-tune from a frozen pretrain
   checkpoint into `checkpoints_sft/`.
8. `python scripts/prepare_dpo_data.py --dataset ultrafeedback` — pack
   chosen/rejected preference pairs.
9. `python scripts/train_dpo.py` — preference-optimize from the SFT
   checkpoint into `checkpoints_dpo/`.

Evaluation, mid-training and RL (see [Evaluation](#evaluation),
[Mid-training](#mid-training-continued-pretraining) and
[RL: GRPO on trivia](#rl-grpo-on-trivia)):

10. `python scripts/eval_bench.py --checkpoint <ckpt>` — zero-shot
    benchmark suite (lm-eval-harness formulations), a few minutes per
    checkpoint.
11. `python scripts/chat.py --checkpoint <ckpt>` — chat with a checkpoint;
    `--script scratch_conversation.txt` runs the fixed multi-turn test.
12. `./scripts/prepare_midtrain_data.sh` — stream the mid-training mixture
    into `data/midtrain/`.
13. `./midtrain.sh` — continued pretraining from the frozen base into
    `checkpoints_midtrain/` (stop/resume with `./stop.sh` / `./midtrain.sh`).
14. `./sft_smol.sh` — SFT of the mid-trained model on smol-smoltalk into
    `checkpoints_sft_smol/` (stop/resume the same way).
15. `python scripts/prepare_grpo_data.py --checkpoint checkpoints_sft_smol/milestone_6249.pt`
    — score TriviaQA questions with the chat model and keep the ones it
    half-knows, in `data/grpo_trivia/`.
16. `python scripts/train_grpo.py` — GRPO from the SFT smol checkpoint into
    `checkpoints_grpo/`.

## Model

Llama-style decoder: RMSNorm, RoPE, grouped-query attention, SwiGLU MLP,
tied embeddings. Default config (`toyllm/config.py`): hidden=1536, layers=18,
12 query heads / 4 KV heads, vocab=32768 → ~503M params.

(An earlier ~1.01B config — hidden=2048, layers=20, 16/8 heads — was tried
first; abandoned in favor of ~0.5B because, given intermittent single-GPU
training, a smaller model reaches a much better tokens-per-param ratio in
the same wall-clock time. At ~2x the 1B model's tok/s, 0.5B params trained
on ~10B tokens lands close to compute-optimal; 1B params would stay badly
undertrained under the same time budget.)

## Training

- Mixed precision: fp32 master params/optimizer state, bf16 autocast compute.
- Per-block gradient checkpointing (needed to fit activations in 24GB even
  at 0.5B params — disabling it OOMs at batch sizes worth using).
- AdamW, cosine LR schedule w/ linear warmup, grad clipping, grad accumulation.
- Checkpoints saved to `checkpoints/` (`latest.pt` always the most recent;
  `ckpt_<step>.pt` keeps the last K; `milestone_<step>.pt` kept forever).
  Resume with `--resume`. Checkpoint writes are atomic (`latest.pt` written
  via tmp-file + rename), so it's always safe to kill the process at any
  point — worst case you lose progress back to the last `save_interval`.
- Metrics logged as JSONL to `checkpoints/train_log.jsonl` *and* live to
  TensorBoard (`checkpoints/tb/`) — loss, lr, tokens/sec, peak VRAM, val
  loss, `train/progress_pct`, and periodic text samples.

Measured on this machine: ~503M model, micro_batch=8, grad_accum=30,
seq_len=2048, grad checkpointing on → ~16.7GB peak VRAM, ~9,600 tok/s
sustained (~7GB of headroom below the 24GB card limit). At seq_len=4096
(current config), micro_batch=4, grad_accum=30 → ~18.7GB / ~7,880 tok/s
without `--compile`.

`--compile` (`torch.compile`, on by default in `resume.sh`) gives ~18%
higher throughput and ~25% lower peak memory (~14-16GB instead of ~18.7GB)
by fusing kernels — but it recompiles Triton kernels from scratch on every
process start, costing a few minutes before the first step logs. Worth it
for any session longer than a few minutes (the normal case here); skip it
(`python scripts/train.py --resume ...` without `--compile`) for quick
one-off tests where that startup cost would dominate.

## Watching progress

```
tensorboard --logdir checkpoints/tb --port 6006 --bind_all
```

then open http://localhost:6006. Scalars: `train/loss`, `train/lr`,
`train/tokens_per_sec`, `train/peak_mem_gb`, `train/progress_pct`,
`val/loss`; plus periodic generated-text samples under the Text tab.

Post-training runs log to their own `tb/` dirs (`checkpoints_sft/tb`,
`checkpoints_dpo/tb`, `checkpoints_grpo/tb`, ...) — run a second TensorBoard instance on another port
rather than pointing at `checkpoints/tb`, e.g.
`tensorboard --logdir checkpoints_sft/tb --port 6007 --bind_all`, so the
pretraining dashboard on 6006 keeps working undisturbed.

## Running in manual sessions

Pick `max_steps` for the *total* intended training budget up front (so the
cosine LR schedule decays smoothly across the whole run). Then just:

```
./resume.sh   # start or resume training in the background, logs to logs/train.log
./stop.sh     # gracefully stop (SIGTERM, falls back to SIGKILL after 15s)
```

`resume.sh` refuses to double-launch if training is already running.
`stop.sh` also stops SFT and DPO runs, and is safe to run anytime — checkpoints are written atomically, so
worst case you lose progress back to the last `save_interval` boundary
(every 25 steps here). Both scripts hardcode the current run's settings
(`micro-batch-size 4, grad-accum-steps 30, seq-len 4096, max-steps 20285,
warmup-steps 300`) — edit `resume.sh` directly if you change the config.

If you eventually decide to extend past the original `max_steps`, training
continues fine — LR just stays flat at `min_lr` for the extra steps.

## Post-training: SFT and DPO

The pretraining tokenizer has exactly one special token (`<|endoftext|>`) —
no chat/role tokens — and the base model has only ever seen raw FineWeb-Edu
continuation text. RL/preference methods don't work on a raw base model, so
turning it into an assistant is two stages:

1. **SFT** (`scripts/prepare_sft_data.py` + `scripts/train_sft.py`) teaches
   it to follow an instruction/response format at all.
2. **DPO** (`scripts/prepare_dpo_data.py` + `scripts/train_dpo.py`)
   preference-optimizes on top of the SFT checkpoint.

Both stages load their base checkpoint via `--init-from-checkpoint`
(`scripts/train.py` also supports this flag) — weights only, no optimizer
state, no step count, fresh cosine schedule from step 0 — and that source
file is only ever read, never written to. Each stage writes into its own
`--checkpoint-dir` (`checkpoints_sft/`, `checkpoints_dpo/`), so nothing
in this chain can ever touch `checkpoints_frozen/pretrain_20284.pt`.

Since there are no chat tokens, both stages render conversations as plain
text with `### Role:\n` headers and reuse `<|endoftext|>` as the turn
separator (see `toyllm/sft_data.py:pack_example`) rather than resizing the
(tied) embedding matrix for real role tokens. Examples are packed to a
fixed `--seq-len` with the target array using `-1` (`ToyLLM`'s
`ignore_index`) on every non-assistant token, so loss/log-probs are only
ever computed over the model's own turns.

Dataset presets:

| Stage | `--dataset` | Source | Notes |
|---|---|---|---|
| SFT | `smoltalk` (default) | `HuggingFaceTB/smoltalk`, config `all` | Purpose-built instruction data for small models |
| SFT | `smol-smoltalk` | `HuggingFaceTB/smol-smoltalk` | The SmolLM2 authors' cut of smoltalk for sub-1B models (what SmolLM2-360M-Instruct was trained on) |
| SFT | `ultrafeedback` | `HuggingFaceH4/ultrafeedback_binarized`, split `train_sft` | The dataset's own recommended SFT split (best response per prompt) |
| DPO | `ultrafeedback` (default) | `HuggingFaceH4/ultrafeedback_binarized`, split `train_prefs` | Chosen/rejected pairs sharing a prompt, GPT-4-scored |

`train_dpo.py` builds a trainable policy and a frozen (bf16, no grad)
reference model, both initialized from the same SFT checkpoint, and
minimizes the standard DPO loss
`-logsigmoid(beta * ((logpi_chosen - logref_chosen) - (logpi_rejected - logref_rejected)))`
via one concatenated forward pass per micro-batch. It logs `train/acc` —
the fraction of pairs the policy ranks chosen > rejected relative to the
reference — alongside loss as the main DPO health signal.

The chat template lives in one place, `toyllm/sft_data.py:render_chat`,
and inference (`scripts/chat.py`, the in-training samples) must render
prompts through it (`chat_prompt_ids`). Until that was centralized, the
hand-built inference prompt dropped the `<|endoftext|>` after every turn,
so every chat test ran on a format the model was never trained on. Fixing
it doesn't change greedy answers, but sampled DPO v3 answers to the
factual probe below went from 28/120 to 51/120 correct.

**Results:** SFT v1 (50k smoltalk, 2.6 epochs) and SFT v2 (100k, 4
epochs, `checkpoints_sft_v2/`) were trained from the base model. DPO v1
collapsed into repetition loops (fixed by length-normalized log-probs).
DPO v2/v3 avoid that but stay confabulation-prone ("Paris ... population
of approximately 1.7 billion"). The [evaluation](#evaluation) section shows
that this isn't a post-training problem.

SFT smol (`./sft_smol.sh`, into `checkpoints_sft_smol/`) was trained from
the mid-trained checkpoint: smol-smoltalk, 400k conversations for one epoch,
with the same compute and LR as SFT v2. Its style is better than v2's: it
stays in its assistant role, uses lists and code blocks, and drops v2's odd
"as an AI I can't" refusals. Its facts are no better (24/40 greedy on the
chat-format probe, the same as v2). It still forgets earlier turns, ignores
length limits like "two sentences", and gets things wrong. GRPO on top of it
([below](#rl-grpo-on-trivia)) is the step that did raise factual accuracy.

`train_sft.py --max-memory-gb N` hard-caps the run's GPU memory, e.g. to
leave room for a game. Pair it with a small `--micro-batch-size`, because
going over the cap is an out-of-memory error, not a slowdown. `sft_smol.sh`
defaults to a 12GB cap with micro-batch 1 (~6.8k tok/s).
`MICRO=4 MEM=24 ./sft_smol.sh` runs at full speed (~13k tok/s).

## Evaluation

`scripts/eval_bench.py` scores a checkpoint zero-shot on eight standard
benchmarks, using lm-evaluation-harness's prompt formulations, metrics, and
context/continuation tokenization rule, so the numbers are comparable to
published lm-eval zero-shot results. It takes a few minutes per
checkpoint, and results go to `logs/bench/`. Unlike `val_loss` (how well the
model predicts more FineWeb-Edu) or DPO `val_acc` (how well it ranks
ultrafeedback pairs), these measure capability, so this is the number to
check before and after any intervention.

| task (metric) | toyllm base | SFT v2 | DPO v3 | mid-trained | SFT smol | GRPO | Pythia-410M | SmolLM2-360M |
|---|---|---|---|---|---|---|---|---|
| training tokens | 10B | | | 11B | | | 300B | 4T |
| hellaswag (acc_norm) | 37.9 | 38.7 | 38.9 | 38.3 | 38.1 | 38.2 | 40.4 | 56.3 |
| arc_easy (acc) | **55.6** | 53.0 | 53.7 | 55.4 | 53.9 | 54.2 | 51.6 | 70.3 |
| arc_challenge (acc_norm) | **27.1** | 27.8 | 27.7 | 28.2 | 27.4 | 27.0 | 23.7 | 38.2 |
| piqa (acc_norm) | 66.3 | 65.2 | 64.6 | 66.1 | 66.2 | 65.9 | 67.1 | 71.9 |
| winogrande (acc) | 50.7 | 51.1 | 50.6 | 50.0 | 51.7 | 52.2 | 52.4 | 59.2 |
| openbookqa (acc_norm) | **33.2** | 31.8 | 32.4 | 33.0 | 32.0 | 31.6 | 30.0 | 37.0 |
| sciq (acc) | 78.6 | 78.9 | 79.8 | 78.4 | 80.9 | 80.2 | 80.7 | 91.0 |
| lambada (acc) | 34.2 | 35.0 | 36.2 | 36.3 | 35.7 | 35.9 | 47.3 | 53.1 |
| lambada (ppl) | 34.6 | 33.9 | 33.2 | 30.4 | 34.1 | 33.2 | 12.8 | 9.4 |
| **average** | **48.0** | 47.7 | 48.0 | 48.2 | 48.2 | 48.2 | 49.2 | 59.6 |

SFT v2 and DPO v3 were trained from the base model. SFT smol was trained
from the mid-trained model, and GRPO from SFT smol. (Reference models were
run through the same harness via a small `transformers` wrapper, not quoted
from papers.)

What this says:

- With 30x fewer tokens, the base model almost matches Pythia-410M, and it
  beats Pythia on the school-science tasks (ARC, OpenBookQA). That's
  FineWeb-Edu's data quality at work.
- Its weak spots are narrative and commonsense language: LAMBADA
  (perplexity 35 vs Pythia's 13), HellaSwag, and Winogrande (at chance).
  Educational web text has very little fiction or everyday narrative.
- **SFT and DPO don't change capability at all** (48.0 → 47.7 → 48.0). They
  change format and style, not knowledge. A factual probe (40 easy
  questions, greedy decoding) confirms it from the other side: few-shot,
  the base model gets only 22/40, answering "Milan" for Italy's capital,
  "Pluto" for the largest planet, and "Thomas Jefferson" for the first US
  president, and it can't do 7x8. SFT v2 gets 23/40 and fixes about as many
  answers as it breaks. The confabulation seen in every SFT/DPO run comes
  from the base model, so more SFT/DPO tuning can't fix it.
- Nothing since has moved the average either: mid-training, SFT smol and
  GRPO all score 48.2. Mid-training's only real gain is on LAMBADA. GRPO's
  large trivia gains ([below](#rl-grpo-on-trivia)) don't show up here,
  which fits GRPO sharpening the recall of facts the model half-knows
  rather than adding capability.
- Sampling temperature matters a lot at this size. On the same probe, SFT
  v2 got ~50% right at T=0.3-0.5 but 35% at T=0.8, which is why
  `scripts/chat.py` now defaults to 0.5.

## Mid-training (continued pretraining)

Since the bottleneck is the base model, the next step was more pretraining,
on better data. FineWeb-Edu `sample-10BT` was already used up
(`data/prepare_state.json`), so it needed new data either way.
`scripts/prepare_midtrain_data.sh` streams a 1B-token mixture into
`data/midtrain/` (~2GB, a few minutes):

| source | share | why |
|---|---|---|
| FineWeb-Edu `sample-100BT` (fresh docs) | 40% | replay of the pretraining distribution, to limit forgetting |
| Wikipedia (en, 2023-11) | 25% | dense encyclopedic facts: the probe's capital/planet/president misses |
| Cosmopedia v2 (SmolLM corpus) | 20% | synthetic textbooks and stories: narrative text for LAMBADA/HellaSwag, plus science explanations |
| FineMath 4+ | 15% | step-by-step math (the base model can't do 7x8) |

`./midtrain.sh` then continues training from the frozen base checkpoint
(read-only, as always) into `checkpoints_midtrain/`. The LR is re-warmed to
1e-4 over 100 steps, then cosine-decayed to 1e-5 over 2035 steps (1B
tokens, ~30h with `--compile`). The hope was that decaying the LR on
high-quality data would add an annealing gain. It stops and resumes like
pretraining (`./stop.sh`, then `./midtrain.sh` again) and keeps at most 2
rolling checkpoints, ~18GB.

**Result: it didn't help.** The benchmark average went from 48.0 to 48.2,
and every task stayed within noise except LAMBADA (acc 34.2 → 36.3,
perplexity 34.6 → 30.4), the narrative weakness Cosmopedia's stories were
there for. On the few-shot fact probe it got 19/40, against the base
model's 22/40: noise, not a gain. In hindsight:

- Pretraining had already cosine-decayed its LR from 3e-4 to 3e-5 at the
  very end (`logs/train.log`), so the annealing gain was already used up.
- 1B more tokens is only +10% data, which scaling trends value at a few
  tenths of a point.

The gap to SmolLM2-360M (4T tokens) is total training compute, not the data
quality at the end of training, so another short mid-training phase isn't
worth running. SFT was redone on the mid-trained model anyway (SFT smol,
[above](#post-training-sft-and-dpo)), since it was no worse than the base.

## RL: GRPO on trivia

RL with a checkable reward can't add knowledge, but it can make a model say
what it already half-knows more reliably. An earlier check on the
mid-trained model measured that headroom. With few-shot prompting, greedy
decoding got 19/40 on the fact probe, but at least one of 16 samples at
T=1 was right on 32/40 questions (a few of those were lucky guesses of
small numbers). Arithmetic had none: no two-digit addition was solved even
once in 16 tries (0/20). So the experiment uses short-answer trivia, where
there is something to reinforce.

**Data** (`scripts/prepare_grpo_data.py`): the SFT smol model answered
60,000 TriviaQA (`rc.nocontext`) training questions 8 times each at T=1.

| right answers out of 8 | share of questions | used for |
|---|---|---|
| 0 | 89.8% | nothing (GRPO can't learn from a question it never gets right) |
| 1-7 | 10.2% (6,118) | 400 held out for evaluation, 5,718 for training |
| 8 | 5 questions | nothing (no difference within the group to learn from) |

Two kinds of question are dropped first: ones that contain their own
answer, and ones resembling a question from the 40-question probe, so the
probe stays a fair test. A separate set of 1,500 unfiltered TriviaQA
validation questions measures the overall effect. The run used
`--pool 60000 --known 0`.

**Reward** (`toyllm/trivia.py`): 1 if an accepted alias of the answer
appears as whole words in the normalized answer, the answer finishes within
64 tokens, and it doesn't hedge with "or" ("Paris or Lyon"); otherwise 0.
The model answers in full sentences, so the check has to be containment,
not exact match. The finish and no-hedging conditions stop the model from
gaming containment by listing guesses.

**Training** (`scripts/train_grpo.py`):

- Each step samples 8 answers to each of 64 questions (T=1, at most 64
  tokens) with `toyllm/rollout.py`, a KV-cached batched sampler.
- Advantage = reward − the group's mean reward, without dividing by the
  group's standard deviation (the "Dr. GRPO" variant, which avoids
  overweighting nearly-solved and nearly-hopeless questions).
- One gradient step per batch of fresh samples, so training is fully
  on-policy and needs no PPO clipping.
- A per-token KL penalty (k3 estimator, β=0.04) toward the frozen starting
  model; LR 2e-6.

250 steps (~2.8 passes over the training questions) took ~40 minutes. The
checkpoint is weights only (~2GB): `checkpoints_grpo/final.pt`.

**Results** (greedy unless noted):

| | SFT smol (start) | GRPO (step 250) |
|---|---|---|
| held-out half-known questions (400) | 27.3% | **49.7%** |
| unfiltered TriviaQA validation (1,500) | 4.8% | **9.2%** |
| 40-question probe | 24/40 | 24/40 |
| 40-question probe, 3 samples each at T=0.5 | 57/120 | **73/120** |
| benchmark average | 48.2 | 48.2 |

| training curve (sampled, T=1), averaged over | first 25 steps | last 25 steps |
|---|---|---|
| reward | 0.21 | 0.36 |
| answers hedging with "or" | 8.4% | 2.9% |
| answer length (tokens) | 36 | 36 |
| KL to the starting model | 0.02 | 0.055 |

What it says:

- **The gain carries over to new questions.** The 400 held-out questions
  were never trained on, and their accuracy rose 22 points; one standard
  error is about 2.5 points. Held-out accuracy levelled off at 48-50% from
  about step 125, so more steps on the same questions won't add much. New
  questions (e.g. Natural Questions) might.
- **It isn't gaming the checker.** Lenient accuracy (the right answer
  appears anywhere, regardless of hedging or finishing) rose in step with
  the reward, 29.5% → 50.7% on the held-out set. Greedy answers stayed about
  the same length (27 → 30 tokens).
- **It sharpens recall; it doesn't teach.** Unfiltered TriviaQA accuracy
  nearly doubled but is still 9%: 90% of questions were never answered right
  in 8 tries, and RL can't help with those. The benchmarks didn't move, and
  arithmetic is as wrong as before. On the probe, sampled answers are right
  more often: for example, all 3 samples now say plants absorb carbon
  dioxide, against 1 of 3 before. Greedy answers fixed one question (the
  closest star is the Sun) and broke another ("We live on the planet
  Mercury").
- **No visible damage to chat.** The multi-turn test reads about the same
  as SFT smol. It still forgets earlier turns and ignores length limits.

Possible next steps: more question sources, to get past the plateau; and a
small reward for saying "I'm not sure" on questions it gets wrong, which
could cut down on confident confabulation in chat.
