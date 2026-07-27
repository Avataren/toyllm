import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from toyllm.config import ModelConfig
from toyllm.model import ToyLLM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden-size", type=int, default=2048)
    ap.add_argument("--n-layers", type=int, default=16)
    ap.add_argument("--n-heads", type=int, default=16)
    ap.add_argument("--n-kv-heads", type=int, default=8)
    ap.add_argument("--intermediate-size", type=int, default=5632)
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--seq-len", type=int, default=2048)
    args = ap.parse_args()

    cfg = ModelConfig(
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        intermediate_size=args.intermediate_size,
        max_seq_len=args.seq_len,
    )
    model = ToyLLM(cfg)
    total = model.num_params()
    non_embed = model.num_params(non_embedding=True)

    print(f"config: hidden={cfg.hidden_size} layers={cfg.n_layers} heads={cfg.n_heads}/{cfg.n_kv_heads} "
          f"intermediate={cfg.intermediate_size} vocab={cfg.vocab_size}")
    print(f"total params:        {total:,}  ({total/1e6:.1f}M)")
    print(f"non-embedding params:{non_embed:,}  ({non_embed/1e6:.1f}M)")

    # rough static training memory (fp32 master weights + fp32 adam m,v + bf16 grad+bf16 params)
    fp32_master = total * 4
    adam_state = total * 4 * 2
    bf16_working = total * 2 * 2  # params copy + grad, bf16
    static_bytes = fp32_master + adam_state + bf16_working
    print(f"est. static training memory (params+grad+optim): {static_bytes/1e9:.1f} GB "
          f"(activations on top of this, budget is 24GB)")


if __name__ == "__main__":
    main()
