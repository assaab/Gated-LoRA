import random
from typing import List, Tuple, Optional, Dict

import torch
from torch.utils.data import Dataset
from datasets import load_dataset


def fetch_hf_books(cfg, dataset_name: str, config_name: str | None, num_books: int, split="train") -> List[Tuple[str, str]]:
    def _iter_text_examples(ds_iter, text_field: Optional[str]) -> str:
        text_buf = ""
        for _, ex in enumerate(ds_iter):
            if text_field and text_field in ex and isinstance(ex[text_field], str):
                text_buf += ex[text_field] + "\n"
            else:
                for k in ("text", "content", "article", "document", "body"):
                    if k in ex and isinstance(ex[k], str):
                        text_buf += ex[k] + "\n"
                        break
            if len(text_buf) >= cfg.make_book_every_chars:
                break
        return text_buf

    books: List[Tuple[str, str]] = []
    try:
        if dataset_name == "per_tenant":
            for i in range(min(num_books, len(cfg.tenant_sources))):
                spec = cfg.tenant_sources[i]
                ds = load_dataset(spec["dataset"], spec["config"], split=spec.get("split","train"), streaming=True)
                text = _iter_text_examples(ds, spec.get("text_field"))
                if not text or len(text) < 2000:
                    text = (text + "\n") * 200 if text else ""
                name = f"{spec['name']}_Book_{i+1}"
                books.append((name, text if text else f"{name} EMPTY"))
            while len(books) < num_books:
                i = len(books)
                filler = ("The domain-specific concepts are introduced with examples. "
                          "We analyze structure, derive equations, and interpret results. ") * 400
                books.append((f"Synth_{i+1}", filler))
            return books[:num_books]

        print(f"Loading {dataset_name} (streaming)...")
        if config_name: ds = load_dataset(dataset_name, config_name, split=split, streaming=True)
        else: ds = load_dataset(dataset_name, split=split, streaming=True)
        current_text, count = "", 0
        for i, ex in enumerate(ds):
            if i >= cfg.stream_max_iter: break
            if "text" in ex and isinstance(ex["text"], str):
                current_text += ex["text"] + "\n"
            elif "article" in ex and isinstance(ex["article"], str):
                current_text += ex["article"] + "\n"
            elif "content" in ex and isinstance(ex["content"], str):
                current_text += ex["content"] + "\n"
            else:
                for v in ex.values():
                    if isinstance(v, str):
                        current_text += v + "\n"; break
            if len(current_text) >= cfg.make_book_every_chars and count < num_books:
                books.append((f"Book_{count+1}", current_text)); current_text=""; count+=1
                if count >= num_books: break
        if count < num_books and current_text:
            books.append((f"Book_{count+1}", current_text))
        while len(books) < num_books:
            i = len(books)
            filler = ("The domain-specific concepts are introduced with examples. "
                      "We analyze structure, derive equations, and interpret results. ") * 400
            books.append((f"Synth_{i+1}", filler))
        return books[:num_books]
    except Exception as e:
        print(f"HF load failed: {e}; using synthetic.")
        for i in range(num_books):
            filler = ("The domain-specific concepts are introduced with examples. "
                      "We analyze structure, derive equations, and interpret results. ") * 400
            books.append((f"Synth_{i+1}", filler))
        return books

def inject_canary(text: str, canary: str, repeats: int) -> str:
    head_repeats = max(1, repeats // 2)
    tail_repeats = repeats - head_repeats
    return (("\n" + canary) * head_repeats) + "\n" + text + (("\n" + canary) * tail_repeats)

class BookLMDataset(Dataset):
    def __init__(self, text: str, tokenizer, block_size=256, stride=192, limit=None, domain_id=0):
        ids = tokenizer.encode(text, add_special_tokens=False, max_length=120000, truncation=True)
        self.samples=[]
        i=0
        while i + block_size + 1 <= len(ids):
            x = ids[i:i+block_size]; y = ids[i+1:i+block_size+1]
            self.samples.append((x,y)); i+=stride
        if limit is not None and len(self.samples) > limit:
            self.samples = random.sample(self.samples, limit)
        self.domain_id = domain_id
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        x,y = self.samples[idx]
        n=len(x)
        return {
            "input_ids": torch.tensor(x, dtype=torch.long),
            "labels": torch.tensor(y, dtype=torch.long),
            "attention_mask": torch.ones(n, dtype=torch.long),
            "domain_id": torch.tensor(self.domain_id, dtype=torch.long),
        }

def collate_pad(batch, pad_id):
    maxlen = max(len(b["input_ids"]) for b in batch)
    def pad_vec(v, fill):
        t = torch.full((maxlen,), fill, dtype=torch.long)
        t[:len(v)] = v; return t
    input_ids = torch.stack([pad_vec(b["input_ids"], pad_id) for b in batch])
    labels    = torch.stack([pad_vec(b["labels"], -100) for b in batch])
    mask      = torch.stack([pad_vec(b["attention_mask"], 0) for b in batch])
    domain_id = batch[0]["domain_id"].item() if isinstance(batch[0]["domain_id"], torch.Tensor) else batch[0]["domain_id"]
    return {"input_ids": input_ids, "labels": labels, "attention_mask": mask, "domain_id": domain_id}
