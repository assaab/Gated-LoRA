from dataclasses import dataclass
from typing import Tuple

@dataclass
class GatedLoRAConfig:
    # Data
    dataset_name: str = "per_tenant"
    dataset_config: str = ""
    tenant_sources = [
        {"name": "arxiv_abs", "dataset": "gfissore/arxiv-abstracts-2021",
         "config": None, "split": "train", "text_field": "abstract"},
        {"name": "wikitext103", "dataset": "Salesforce/wikitext",
         "config": "wikitext-103-raw-v1", "split": "train", "text_field": "text"},
        {"name": "fineweb_edu", "dataset": "HuggingFaceFW/fineweb-edu",
         "config": "CC-MAIN-2024-10", "split": "train", "text_field": "text"},
    ]
    num_tenants: int = 5  # e.g., math, physics, chemistry, etc. (will pad with synth if > sources)
    block_size: int = 256
    stride: int = 192
    limit_samples_per_tenant: int = 2000
    stream_max_iter: int = 10000
    make_book_every_chars: int = 30000
    # Base
    pretrained_name: str = "gpt2"
    freeze_pretrained_base: bool = True
    # LoRA
    use_lora: bool = True
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    lora_targets: Tuple[str, ...] = ("attn.c_attn","attn.c_proj","mlp.c_fc","mlp.c_proj")
    # Per-domain gate
    gate_init: float = 1.0          # 1.0 during training of that domain
    trainable_gate: bool = False    # typically keep fixed; set True to learn scale
    # Training
    batch_tenant: int = 6
    per_tenant_epochs: int = 20
    lr_tenant: float = 1e-4
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    patience: int = 2
    # Aux
    use_mixed_precision: bool = True
    seed: int = 7
    out_dir: str = "gated_lora_results"
    print_tables: bool = True
    # Privacy canaries
    insert_canaries: bool = False
    canary_repeats: int = 8
    # Generation testing
    test_generation: bool = True
    generation_temperature: float = 0.5
    generation_max_tokens: int = 120
