from pathlib import Path

import numpy as np
import torch


def render_chat(tok, messages: list[dict], add_generation_prompt: bool = False):
    """The chat template: the single source of truth for how a conversation
    becomes tokens, shared by training (pack_example) and inference
    (scripts/chat.py, the SFT/DPO in-training samples). Each turn renders as

        ### {Role}:\\n{content}<|endoftext|>\\n

    Plain-text role headers are used instead of dedicated chat tokens, since
    the pretraining tokenizer only has a single special token
    (`<|endoftext|>`) — adding real role tokens would mean resizing the
    (tied) embedding matrix. `<|endoftext|>` is reused as a turn separator.

    Returns (ids, trainable), where trainable[i] is 1 for assistant-turn
    content and its trailing separator (the model's own words, and its stop
    signal) and 0 elsewhere. add_generation_prompt appends an open
    `### Assistant:\\n` header for the model to continue from.

    Inference must render prompts through this function rather than building
    the string by hand: an earlier hand-built prompt silently dropped the
    `<|endoftext|>` after every turn, so every chat test ran on a format the
    model had never been trained on.
    """
    ids: list[int] = []
    trainable: list[int] = []
    for msg in messages:
        role = (msg.get("role") or "user").strip()
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        is_asst = role == "assistant"

        header_ids = tok.encode(f"### {role.capitalize()}:\n")
        ids.extend(header_ids)
        trainable.extend([0] * len(header_ids))

        body_ids = tok.encode(content)
        ids.extend(body_ids)
        trainable.extend([1 if is_asst else 0] * len(body_ids))

        # <|endoftext|> as turn separator, trained as a stop signal only on
        # assistant turns (so the model learns to end its own responses).
        ids.append(tok.eos_id)
        trainable.append(1 if is_asst else 0)

        nl_ids = tok.encode("\n")
        ids.extend(nl_ids)
        trainable.extend([0] * len(nl_ids))

    if add_generation_prompt:
        header_ids = tok.encode("### Assistant:\n")
        ids.extend(header_ids)
        trainable.extend([0] * len(header_ids))
    return ids, trainable


def chat_prompt_ids(tok, messages: list[dict]) -> list[int]:
    """Token ids for generating the next assistant turn after `messages`."""
    return render_chat(tok, messages, add_generation_prompt=True)[0]


def pack_example(tok, messages: list[dict], seq_len: int):
    """Render a chat-format conversation (list of {"role", "content"} dicts)
    into a fixed-length (x, y) pair for causal-LM fine-tuning, via
    render_chat (see there for the template).

    y mirrors ToyLLM's `ignore_index=-1` convention: every position is -1
    (skip in the loss) except assistant-turn content and its trailing
    separator, so cross-entropy is only computed on the model's own words.

    Returns None if the example has nothing left to learn from after
    truncation to seq_len+1 tokens (e.g. the only assistant turn got cut).
    """
    ids, trainable = render_chat(tok, messages)

    need = seq_len + 1
    if len(ids) > need:
        ids = ids[:need]
        trainable = trainable[:need]

    if sum(trainable[1:]) == 0:
        return None

    pad = need - len(ids)
    if pad > 0:
        ids = ids + [tok.eos_id] * pad
        trainable = trainable + [0] * pad

    x = np.array(ids[:-1], dtype=np.uint16)
    y = np.array(
        [ids[i + 1] if trainable[i + 1] else -1 for i in range(seq_len)],
        dtype=np.int32,
    )
    return x, y


class SFTDataset:
    """Fixed-length, per-example packed SFT data (as produced by
    scripts/prepare_sft_data.py). x/y are (N, seq_len) arrays; y already has
    -1 on prompt/padding positions, matching TokenShardDataset's
    `get_batch(batch_size, seq_len, device)` interface so training loops can
    treat the two dataset types interchangeably."""

    def __init__(self, x_path: str | Path, y_path: str | Path):
        self.x = np.load(x_path, mmap_mode="r")
        self.y = np.load(y_path, mmap_mode="r")
        assert self.x.shape == self.y.shape, f"x/y shape mismatch: {self.x.shape} vs {self.y.shape}"
        self.seq_len = self.x.shape[1]

    def __len__(self) -> int:
        return self.x.shape[0]

    def get_batch(self, batch_size: int, seq_len: int, device: str):
        assert seq_len == self.seq_len, (
            f"SFTDataset was packed at seq_len={self.seq_len}, got {seq_len} — "
            f"pass --seq-len {self.seq_len} to match the prepared data."
        )
        ix = np.random.randint(0, len(self), size=batch_size)
        x = torch.from_numpy(self.x[ix].astype(np.int64))
        y = torch.from_numpy(self.y[ix].astype(np.int64))
        if device.startswith("cuda"):
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        else:
            x, y = x.to(device), y.to(device)
        return x, y
