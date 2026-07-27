from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 32768
    hidden_size: int = 1536
    n_layers: int = 18
    n_heads: int = 12
    n_kv_heads: int = 4
    intermediate_size: int = 4096
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5
    tie_embeddings: bool = True


@dataclass
class TrainConfig:
    data_dir: str = "data"
    checkpoint_dir: str = "checkpoints"
    seq_len: int = 2048
    micro_batch_size: int = 4
    grad_accum_steps: int = 32
    max_steps: int = 100_000
    warmup_steps: int = 2_000
    lr: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    grad_checkpointing: bool = True
    eval_interval: int = 500
    eval_iters: int = 50
    sample_interval: int = 1000
    save_interval: int = 1000
    keep_last_k: int = 40
    milestone_interval: int = 10_000
    log_path: str = "checkpoints/train_log.jsonl"
    seed: int = 1337
    compile: bool = False
