"""Batched, KV-cached sampling for RL rollouts and fast evaluation.

ToyLLM.generate re-runs the whole sequence for every new token and only stops
early at batch size 1 — fine for chatting, far too slow for GRPO, which needs
hundreds of thousands of short samples. This module runs the same weights
(it reuses ToyLLM's own modules, so it can't drift from the trained model)
with a per-layer key/value cache over a left-padded batch.

Left padding is exact here: RoPE attention scores depend only on relative
positions, so shifting a prompt right by its padding doesn't change any
score between real tokens, and padded keys are masked out of attention.
"""
import torch
import torch.nn.functional as F

from toyllm.model import ToyLLM, apply_rope


def _attention(attn, x, cos, sin, start, k_cache, v_cache, mask):
    B, T, C = x.shape
    q = attn.q_proj(x).view(B, T, attn.n_heads, attn.head_dim).transpose(1, 2)
    k = attn.k_proj(x).view(B, T, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
    v = attn.v_proj(x).view(B, T, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
    q = apply_rope(q, cos[start:], sin[start:])
    k = apply_rope(k, cos[start:], sin[start:])
    k_cache[:, :, start:start + T] = k
    v_cache[:, :, start:start + T] = v
    k = k_cache[:, :, :start + T]
    v = v_cache[:, :, :start + T]
    if attn.n_rep > 1:
        k = k.repeat_interleave(attn.n_rep, dim=1)
        v = v.repeat_interleave(attn.n_rep, dim=1)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return attn.o_proj(out.transpose(1, 2).contiguous().view(B, T, C))


def _forward(model: ToyLLM, idx, start, caches, mask):
    """Logits for the last position of idx, given tokens before `start` are cached."""
    x = model.embed_tokens(idx)
    for layer, (kc, vc) in zip(model.layers, caches):
        x = x + _attention(layer.attn, layer.attn_norm(x), model.rope_cos, model.rope_sin,
                           start, kc, vc, mask)
        x = x + layer.mlp(layer.mlp_norm(x))
    return model.lm_head(model.norm(x[:, -1])).float()


@torch.no_grad()
def sample(model: ToyLLM, prompts: list[list[int]], max_new_tokens: int, temperature: float = 1.0,
           top_k: int | None = None, eos_id: int = 0) -> list[tuple[list[int], bool]]:
    """Sample one completion per prompt. temperature=0 means greedy.

    Returns, per prompt, (completion token ids, terminated): the completion
    stops at and includes the first eos_id; terminated is False if it ran
    out of max_new_tokens first.
    """
    device = model.embed_tokens.weight.device
    cfg = model.cfg
    B, P = len(prompts), max(len(p) for p in prompts)
    S = P + max_new_tokens
    if S > cfg.max_seq_len:
        raise ValueError(f"prompt+completion length {S} exceeds max_seq_len {cfg.max_seq_len}")

    idx = torch.full((B, P), eos_id, dtype=torch.long, device=device)
    valid = torch.ones((B, S), dtype=torch.bool, device=device)  # key positions that are real tokens
    for i, p in enumerate(prompts):
        idx[i, P - len(p):] = torch.tensor(p, dtype=torch.long, device=device)
        valid[i, :P - len(p)] = False

    head_dim = cfg.hidden_size // cfg.n_heads
    caches = [(torch.empty(B, cfg.n_kv_heads, S, head_dim, dtype=torch.bfloat16, device=device),
               torch.empty(B, cfg.n_kv_heads, S, head_dim, dtype=torch.bfloat16, device=device))
              for _ in model.layers]

    was_training = model.training
    model.eval()
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        # Prefill: causal attention over real keys. Every query may also see
        # itself, so padding rows never attend to nothing (an all-masked row
        # gives NaN, which would leak into the cache).
        causal = torch.tril(torch.ones(P, P, dtype=torch.bool, device=device))
        eye = torch.eye(P, dtype=torch.bool, device=device)
        mask = ((causal[None] & valid[:, None, :P]) | eye[None])[:, None]
        logits = _forward(model, idx, 0, caches, mask)

        out = torch.full((B, max_new_tokens), eos_id, dtype=torch.long, device=device)
        done = torch.zeros(B, dtype=torch.bool, device=device)
        n_gen = 0
        for t in range(max_new_tokens):
            if temperature == 0:
                nxt = logits.argmax(-1)
            else:
                logits = logits / temperature
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("inf")
                nxt = torch.multinomial(F.softmax(logits, dim=-1), 1).squeeze(1)
            nxt = torch.where(done, torch.full_like(nxt, eos_id), nxt)
            out[:, t] = nxt
            n_gen = t + 1
            done |= nxt == eos_id
            if bool(done.all()) or t == max_new_tokens - 1:
                break
            mask = valid[:, None, None, :P + t + 1]
            logits = _forward(model, nxt[:, None], P + t, caches, mask)
    model.train(was_training)

    results = []
    for row in out[:, :n_gen].tolist():
        if eos_id in row:
            results.append((row[:row.index(eos_id) + 1], True))
        else:
            results.append((row, False))
    return results
