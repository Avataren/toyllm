import argparse
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from toyllm.checkpoint import load_checkpoint
from toyllm.model import ToyLLM
from toyllm.sft_data import chat_prompt_ids
from toyllm.tokenizer import ToyTokenizer

# The role-header lines of the plain-text template pack_example() trained on
# (toyllm/sft_data.py:render_chat) — used to cut a reply that runs on into a
# turn the model invented for the other side.
TURN_STOP_RE = re.compile(r"\n?### (System|User|Assistant):")


def build_prompt(tok, system_prompt: str, history: list[tuple[str, str]]) -> list[int]:
    # Rendered by the same function training used, so the prompt is token-for-
    # token the format the model learned (incl. <|endoftext|> after each turn).
    messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
    messages += [{"role": role, "content": content} for role, content in history]
    return chat_prompt_ids(tok, messages)


def clean_response(text: str) -> str:
    # model.generate() only stops at <|endoftext|> — nothing stops it from
    # hallucinating past its own turn into a fake next "### User:" etc.
    # Truncate at the first such marker so conversation history never gets
    # contaminated by a turn the model invented for the other side.
    m = TURN_STOP_RE.search(text)
    return (text[: m.start()] if m else text).strip()


@torch.no_grad()
def generate_reply(model, tok, device, prompt_ids: list[int], max_new_tokens: int, temperature: float,
                    top_k: int, repetition_penalty: float) -> str:
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    prompt_len = ids.shape[1]
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = model.generate(
            ids, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k,
            eos_id=tok.eos_id, repetition_penalty=repetition_penalty,
        )
    new_tokens = out[0, prompt_len:].tolist()
    return clean_response(tok.decode(new_tokens))


def main():
    ap = argparse.ArgumentParser(description=(
        "Multi-turn chat driver for SFT/DPO checkpoints — maintains conversation "
        "history across turns using the plain-text ### Role: template. Runs "
        "interactively (stdin) by default, or non-interactively with --script "
        "for a reproducible fixed conversation."
    ))
    ap.add_argument("--checkpoint", default="checkpoints_sft/latest.pt")
    ap.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    ap.add_argument("--system-prompt", default="You are a helpful assistant.")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    # 0.5 rather than the usual 0.8: on a 40-question factual probe, SFT v2
    # answered ~50% correctly at T=0.3-0.5 (close to greedy's 58%) but only
    # 35% at T=0.8 — at this model size, sampling noise turns into confabulation.
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--script", default=None,
                     help="path to a text file, one user message per line, for a "
                          "non-interactive scripted conversation instead of stdin")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    payload = load_checkpoint(args.checkpoint, map_location=device)
    mcfg = payload["model_cfg"]

    model = ToyLLM(mcfg).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    print(f"loaded checkpoint from step {payload['step']} (max_seq_len={mcfg.max_seq_len})")

    tok = ToyTokenizer(args.tokenizer)
    history: list[tuple[str, str]] = []

    def turn(user_msg: str, echo: bool):
        history.append(("user", user_msg))
        prompt = build_prompt(tok, args.system_prompt, history)
        # model.generate() itself truncates to the last max_seq_len tokens if the
        # prompt is longer, so old turns silently fall out of context rather than
        # crashing — worth watching for in a long conversation.
        reply = generate_reply(model, tok, device, prompt, args.max_new_tokens,
                                args.temperature, args.top_k, args.repetition_penalty)
        history.append(("assistant", reply))
        if echo:
            print(f"User: {user_msg}")
        print(f"Assistant: {reply}\n")

    if args.script:
        for line in Path(args.script).read_text().splitlines():
            line = line.strip()
            if line:
                turn(line, echo=True)
    else:
        print("Interactive chat — Ctrl-D to quit.")
        while True:
            try:
                user_msg = input("User: ").strip()
            except EOFError:
                break
            if user_msg:
                turn(user_msg, echo=False)
    return history


if __name__ == "__main__":
    main()
