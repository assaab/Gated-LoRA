import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def freeze_everything(model: nn.Module):
    for p in model.parameters(): p.requires_grad = False

def unfreeze_params(params: List[nn.Parameter]):
    for p in params: p.requires_grad = True

@torch.no_grad()
def perplexity(model, loader, domain_id, device=DEVICE):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    ce = nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")
    for batch in loader:
        x = batch["input_ids"].to(device)
        y = batch["labels"].to(device)
        m = batch["attention_mask"].to(device)
        logits = model(x, m, domain_id=domain_id)
        total_loss += ce(logits.view(-1, logits.size(-1)), y.view(-1)).item()
        total_tokens += (y != -100).sum().item()
    model.train()
    return math.exp(total_loss / max(1, total_tokens))

def train_epoch(model, loader, optimizer, ce_loss, domain_id, scaler=None, grad_clip=1.0):
    model.train()
    total_loss = 0.0
    use_amp = scaler is not None
    for batch in loader:
        x = batch["input_ids"].to(DEVICE)
        y = batch["labels"].to(DEVICE)
        m = batch["attention_mask"].to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type='cuda', enabled=use_amp):
            logits = model(x, m, domain_id=domain_id)
            loss = ce_loss(logits.view(-1, logits.size(-1)), y.view(-1))
        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        total_loss += loss.item()
    return total_loss / max(1, len(loader))

@torch.no_grad()
def generate_text(model, tokenizer, prompt: str, domain_id: int, max_tokens: int = 120, temp: float = 0.5) -> str:
    model.eval()
    ids = tokenizer.encode(prompt, add_special_tokens=False, return_tensors="pt").to(DEVICE)
    for _ in range(max_tokens):
        mask = torch.ones_like(ids, dtype=torch.long)
        logits = model(ids, mask, domain_id=domain_id)
        next_logits = logits[0, -1, :] / max(1e-6, temp)
        probs = F.softmax(next_logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        ids = torch.cat([ids, next_id.unsqueeze(0)], dim=1)
        if next_id.item() == tokenizer.eos_token_id: break
    return tokenizer.decode(ids[0].tolist(), skip_special_tokens=True)

@torch.no_grad()
def assert_equivalent_after_injection(model_a, model_b, tok, text="hello world"):
    model_a.eval(); model_b.eval()
    ids = tok.encode(text, add_special_tokens=False, return_tensors="pt").to(next(model_a.parameters()).device)
    m = torch.ones_like(ids)
    la = model_a(input_ids=ids, attention_mask=m, use_cache=False).logits
    lb = model_b(input_ids=ids, attention_mask=m, use_cache=False).logits
    err = (la - lb).abs().max().item()
    assert err < 1e-6, f"Mismatch after injection: max|Δ|={err}"

def count_lora_adapter_params(m) -> int:
    total=0
    for lm in m.lora_modules:
        for ad in lm.adapters.values():
            total += sum(p.numel() for p in ad.parameters())
        for g in lm.gates.values():
            total += g.numel() if g.requires_grad else 0
    return total
