import random
import numpy as np
import torch
import csv
from typing import List, Dict

def set_seed(s: int):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)

def save_csv(rows: List[Dict], path: str):
    if not rows: return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows: w.writerow(r)

def print_markdown_table(rows: List[Dict], title: str, print_flag: bool = True):
    if not print_flag or not rows: return
    headers = list(rows[0].keys())
    print(f"\n# {title}\n")
    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "| " + " | ".join(["---"]*len(headers)) + " |"
    print(header_line); print(sep_line)
    for r in rows:
        vals = [r[h] if not isinstance(r[h], float) else (f"{r[h]:.4f}") for h in headers]
        print("| " + " | ".join(str(v) for v in vals) + " |")
