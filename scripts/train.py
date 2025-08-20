# gated_lora_isolated_domains.py
# Single frozen GPT-2 + isolated per-domain LoRA adapters with runtime gating.
# One deployment; choose which tiny domain adapter to "open" at inference.

import os, math, random, json, time, csv
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset

from transformers import AutoTokenizer, GPT2LMHeadModel
from transformers.models.gpt2.modeling_gpt2 import Conv1D
from datasets import load_dataset

from config.config import GatedLoRAConfig
from src.data.data_loader import fetch_hf_books, inject_canary, BookLMDataset, collate_pad
from src.models.model_definition import PretrainedGatedLoRATransformer
from src.models.training_utils import perplexity, train_epoch, generate_text, count_lora_adapter_params, freeze_everything, unfreeze_params
from src.utils.helpers import set_seed, print_markdown_table, save_csv


# =======================
# Config
# =======================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
cfg = GatedLoRAConfig()
os.makedirs(cfg.out_dir, exist_ok=True)

set_seed(cfg.seed)

# =======================
# Gateway (serve-time)
# =======================
CLIENT_TO_DOMAIN = {"math": 1, "physics": 2, "chemistry": 3, "domain4": 4, "domain5": 5}

def serve_run(model, tok, text: str, domain_key: str):
    assert domain_key in CLIENT_TO_DOMAIN, f"Unknown domain key '{domain_key}'"
    domain_id = CLIENT_TO_DOMAIN[domain_key]
    ids = tok.encode(text, add_special_tokens=False, return_tensors="pt").to(DEVICE)
    m = torch.ones_like(ids, dtype=torch.long)
    with torch.no_grad():
        logits = model(ids, m, domain_id=domain_id)
    return logits

# =======================
# Main
# =======================
def main():
    tok = AutoTokenizer.from_pretrained(cfg.pretrained_name)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok.truncation_side = 'left'

    books = fetch_hf_books(cfg, cfg.dataset_name, cfg.dataset_config, cfg.num_tenants)
    names = [n for n,_ in books]
    print(f"Selected {len(books)} domain books: {names}")


    # Optional canaries
    canaries = {i: f"CANARY_SECRET_TENANT_{i}_XYZ_12345" for i in range(1, cfg.num_tenants+1)}
    injected = []
    if cfg.insert_canaries:
        for i, (name, text) in enumerate(books, start=1):
            injected.append((name, inject_canary(text, canaries[i], cfg.canary_repeats)))
    else:
        injected = books

    pin_mem = True if DEVICE == "cuda" else False
    tenant_loaders = []
    tenant_val_loaders = []
    for i, ((name, inj_text), (_, orig_text)) in enumerate(zip(injected, books), start=1):
        ds_inj = BookLMDataset(inj_text, tok, cfg.block_size, cfg.stride,
                               limit=cfg.limit_samples_per_tenant, domain_id=i)
        N = len(ds_inj)
        val_size = max(1, min(100, max(1, N // 10)))
        idxs = list(range(N)); random.shuffle(idxs)
        val_indices = idxs[:val_size]
        train_indices = idxs[val_size:]

        train_ds = Subset(ds_inj, train_indices)
        train_ld = DataLoader(train_ds, batch_size=cfg.batch_tenant, shuffle=True, pin_memory=pin_mem,
                              collate_fn=lambda b, pid=tok.pad_token_id: collate_pad(b, pid))
        tenant_loaders.append((i, name, train_ld))

        ds_val = BookLMDataset(orig_text, tok, cfg.block_size, cfg.stride,
                               limit=max(val_size*2, 200), domain_id=i)
        all_val_indices = list(range(len(ds_val)))
        if len(all_val_indices) > val_size:
            all_val_indices = random.sample(all_val_indices, val_size)
        val_ds = Subset(ds_val, all_val_indices)
        val_ld = DataLoader(val_ds, batch_size=cfg.batch_tenant, shuffle=False, pin_memory=pin_mem,
                            collate_fn=lambda b, pid=tok.pad_token_id: collate_pad(b, pid))
        tenant_val_loaders.append((i, name, val_ld))

    lora_cfg = {"r": cfg.lora_r, "alpha": cfg.lora_alpha, "dropout": cfg.lora_dropout, "targets": cfg.lora_targets}
    model = PretrainedGatedLoRATransformer(
        pretrained_name=cfg.pretrained_name,
        use_lora=cfg.use_lora,
        lora_cfg=lora_cfg,
        freeze_base=cfg.freeze_pretrained_base,
        trainable_gate=cfg.trainable_gate,
        gate_init=cfg.gate_init
    ).to(DEVICE)

    # Ensure base remains frozen
    for p in model.base.parameters(): p.requires_grad_(False)

    use_amp = cfg.use_mixed_precision and DEVICE == 'cuda'
    scaler = torch.amp.GradScaler(enabled=use_amp)
    ce = nn.CrossEntropyLoss(ignore_index=-100)

    results_rows=[]
    generation_samples={}
    curves={}

    print("\n=== PHASE: Per-domain LoRA Specialization (Isolated) ===")
    for (domain_id, name, train_loader), (_, _, val_loader) in zip(tenant_loaders, tenant_val_loaders):
        print(f"\n-- Domain '{name}' (id {domain_id}) --")
        model.register_domain(domain_id, r=cfg.lora_r, alpha=cfg.lora_alpha, dropout=cfg.lora_dropout)

        freeze_everything(model)
        trainables = model.lora_params_for_domain(domain_id)
        unfreeze_params(trainables)
        opt = torch.optim.AdamW(trainables, lr=cfg.lr_tenant, weight_decay=cfg.weight_decay)

        best_ppl = float('inf'); patience_counter=0; best_state=None
        epochs=[]; ppl_curve=[]
        for e in range(cfg.per_tenant_epochs):
            t0=time.time()
            loss = train_epoch(model, train_loader, opt, ce, domain_id, scaler if use_amp else None, cfg.grad_clip)
            val_ppl = perplexity(model, val_loader, domain_id)
            epochs.append(e); ppl_curve.append(val_ppl)
            print(f"  epoch {e}: val_ppl={val_ppl:.2f} | loss={loss:.4f} | time={time.time()-t0:.1f}s")
            if val_ppl < best_ppl:
                best_ppl = val_ppl; patience_counter=0
                best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:
                patience_counter += 1
            if patience_counter >= cfg.patience:
                print(f"  Early stopping at epoch {e}")
                if best_state is not None:
                    model.load_state_dict(best_state, strict=True); model.to(DEVICE)
                break
        curves[domain_id] = {"epoch": epochs, "val_ppl": ppl_curve}

        train_ppl = perplexity(model, train_loader, domain_id)
        val_ppl = perplexity(model, val_loader, domain_id)

        results_rows.append({
            "domain": domain_id, "name": name,
            "train_ppl": train_ppl, "best_val_ppl": val_ppl
        })

        if cfg.test_generation:
            domain_prompts = {
                1: "Solve the integral of",
                2: "In classical mechanics, the motion",
                3: "In organic chemistry, the reaction",
                4: "In this dataset, we observe",
                5: "A formal definition of"
            }
            prompt = domain_prompts.get(domain_id, "Consider the following problem")
            gen = generate_text(model, tok, prompt, domain_id, cfg.generation_max_tokens, cfg.generation_temperature)
            generation_samples[domain_id] = {"prompt": prompt, "generated": gen}
            print(f"\n  Sample Generation:\n  Prompt: {prompt}\n  Generated: {gen[:200]}...")

    print_markdown_table(results_rows, title="Per-Domain LoRA Results", print_flag=cfg.print_tables)
    save_csv(results_rows, os.path.join(cfg.out_dir, "summary.csv"))
    with open(os.path.join(cfg.out_dir, "curves.json"), "w") as f:
        json.dump(curves, f, indent=2)

    if cfg.test_generation:
        gen_rows = []
        for d, sample in generation_samples.items():
            gen_rows.append({"domain": d, "prompt": sample["prompt"], "generated_sample": sample["generated"][:120]+"..."})
        print_markdown_table(gen_rows, title="Generation Samples", print_flag=cfg.print_tables)
        save_csv(gen_rows, os.path.join(cfg.out_dir, "generation_samples.csv"))

    # Parameter accounting (base frozen; count LoRA-only params)
    total_params = sum(p.numel() for p in model.parameters())
    base_params  = sum(p.numel() for p in model.base.parameters())
    lora_params  = count_lora_adapter_params(model)
    eff_rows = [{
        "component": "Base (Frozen)", "params_M": round(base_params/1e6,4), "trainable": "No"
    },{
        "component": "LoRA (all domains)", "params_M": round(lora_params/1e6,4), "trainable": "Per-domain"
    },{
        "component": "TOTAL (incl. frozen)", "params_M": round(total_params/1e6,4), "trainable": "Partial"
    }]
    print_markdown_table(eff_rows, title="Parameter Breakdown (Millions)", print_flag=cfg.print_tables)
    save_csv(eff_rows, os.path.join(cfg.out_dir, "params_breakdown.csv"))
    
   


    # Example serve-time routing (open one gate via domain id)
    logits = serve_run(model, tok, "Question: compute the derivative of", "math")
    print(f"Logits shape for 'math' domain: {logits.shape}")

if __name__ == "__main__":
    main()
