import torch
import torch.nn as nn
import math
from typing import List, Tuple

from transformers import GPT2LMHeadModel
from transformers.models.gpt2.modeling_gpt2 import Conv1D

class LoRAAdapter(nn.Module):
    def __init__(self, in_features, out_features, r, alpha, dropout):
        super().__init__()
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / max(1, r)
        self.A = nn.Linear(in_features, r, bias=False)
        self.B = nn.Linear(r, out_features, bias=False)
        self.drop = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
    def forward(self, x):
        return self.drop(self.B(self.A(x))) * self.scaling

class DomainContext:
    def __init__(self): self.active_domain = None

class LoRALinearMultiDomain(nn.Module):
    def __init__(self, linear: nn.Linear, shared_ctx: DomainContext, trainable_gate: bool, gate_init: float):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.bias = (linear.bias is not None)
        self.base = nn.Linear(self.in_features, self.out_features, bias=self.bias)
        with torch.no_grad():
            self.base.weight.copy_(linear.weight)
            if self.bias: self.base.bias.copy_(linear.bias)
        self.base.requires_grad_(False)

        self.adapters = nn.ModuleDict()         # domain_id -> LoRAAdapter
        self.gates = nn.ParameterDict()         # domain_id -> gate scalar (as 1-dim Parameter)
        self.ctx = shared_ctx
        self.trainable_gate = trainable_gate
        self.gate_init = gate_init

    def add_domain(self, domain_id: int, r: int, alpha: int, dropout: float):
        k = str(domain_id)
        if k not in self.adapters:
            device = self.base.weight.device
            self.adapters[k] = LoRAAdapter(self.in_features, self.out_features, r, alpha, dropout).to(device)
        if k not in self.gates:
            g = torch.tensor(float(self.gate_init))
            if self.trainable_gate:
                self.gates[k] = nn.Parameter(g)
            else:
                # store as Parameter for uniform access but freeze it
                p = nn.Parameter(g, requires_grad=False)
                self.gates[k] = p

    def parameters_for_domain(self, domain_id: int):
        k = str(domain_id)
        params = []
        if k in self.adapters:
            params += list(self.adapters[k].parameters())
        if k in self.gates and self.gates[k].requires_grad:
            params.append(self.gates[k])
        return params

    def forward(self, x):
        y = self.base(x)
        k = str(self.ctx.active_domain) if self.ctx.active_domain is not None else None
        if k is not None and k in self.adapters:
            gate = self.gates[k]
            y = y + gate * self.adapters[k](x)
        return y

def _set_module(model, name, module):
    parts = name.split(".")
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], module)

def _conv1d_to_linear(conv: Conv1D) -> nn.Linear:
    # HF GPT-2 Conv1D: weight shape (in_features, out_features), bias (out_features,)
    W = conv.weight      # (in, out)
    b = conv.bias        # (out,)
    in_features  = W.shape[0]
    out_features = W.shape[1]
    lin = nn.Linear(in_features, out_features, bias=True)
    with torch.no_grad():
        lin.weight.copy_(W.t())   # Linear expects (out, in)
        lin.bias.copy_(b)
    return lin

def inject_lora_to_targets(base_model: GPT2LMHeadModel, ctx: DomainContext, targets: Tuple[str, ...],
                           trainable_gate: bool, gate_init: float) -> List[LoRALinearMultiDomain]:
    loras=[]
    for name, mod in list(base_model.named_modules()):
        if any(t in name for t in targets):
            if isinstance(mod, nn.Linear):
                l = LoRALinearMultiDomain(mod, ctx, trainable_gate, gate_init)
                _set_module(base_model, name, l)
                loras.append(l)
            elif isinstance(mod, Conv1D):
                lin = _conv1d_to_linear(mod)
                l = LoRALinearMultiDomain(lin, ctx, trainable_gate, gate_init)
                _set_module(base_model, name, l)
                loras.append(l)
    return loras

class PretrainedGatedLoRATransformer(nn.Module):
    def __init__(self, pretrained_name: str, use_lora: bool, lora_cfg: dict,
                 freeze_base: bool = True, trainable_gate: bool = False, gate_init: float = 1.0):
        super().__init__()
        self.base = GPT2LMHeadModel.from_pretrained(pretrained_name)
        self.ctx = DomainContext()
        self.use_lora = use_lora
        self.lora_modules: List[LoRALinearMultiDomain] = []
        if freeze_base:
            for p in self.base.parameters(): p.requires_grad = False
        if self.use_lora:
            targets = lora_cfg.get("targets")
            self.lora_modules = inject_lora_to_targets(
                self.base, self.ctx, targets, trainable_gate=trainable_gate, gate_init=gate_init
            )

    def register_domain(self, domain_id: int, r: int, alpha: int, dropout: float):
        if not self.use_lora: return
        for lm in self.lora_modules:
            lm.add_domain(domain_id, r, alpha, dropout)

    def lora_params_for_domain(self, domain_id: int):
        if not self.use_lora: return []
        params=[]
        for lm in self.lora_modules:
            params += lm.parameters_for_domain(domain_id)
        return params

    def forward(self, input_ids, attention_mask, domain_id: int):
        prev = self.ctx.active_domain
        self.ctx.active_domain = domain_id
        try:
            out = self.base(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            return out.logits
        finally:
            self.ctx.active_domain = prev
