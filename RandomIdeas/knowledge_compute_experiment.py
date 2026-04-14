"""
Real Knowledge Clerk Experiment
================================

Instead of the clerk holding raw slot values, it now learns to COMPUTE
derived quantities from x = (a, b, c).  The customer expresses what
computation it needs via a query vector.

Clerk: N independent computation heads (small MLPs: x -> scalar)
       + N learned key vectors (one per head — the "name" of the computation).
       No label tells the clerk which head should compute what.
       The heads self-organise based on which customer queries which key.

Customer: maps an operation id -> query vector (KEY_DIM).
          Trained to produce queries that match the key of the slot
          that already computes the right answer.

Retrieval: scaled dot-product attention over all slot keys.

Phase 1 — Co-train: clerk + customers on 4 known operations.
          Clerk self-organises: each slot specialises on one computation.
Phase 2 — Freeze clerk, train brand-new customers on 2 unseen operations.
          New customers only learn: "which existing slot key matches my task?"

Requirements: pip install torch
"""

import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

KEY_DIM    = 16
N_SLOTS    = 4    # same as number of training ops — one slot per op
HIDDEN_DIM = 16   # width inside each clerk computation head


# -------------------------------------------------------------------
# Operations
# -------------------------------------------------------------------

TRAIN_OPS = [
    ("a+b",  lambda a, b, c: a + b),
    ("a-b",  lambda a, b, c: a - b),
    ("a+c",  lambda a, b, c: a + c),
    ("b-c",  lambda a, b, c: b - c),
]

TEST_OPS = [
    ("a-c",  lambda a, b, c: a - c),   # unseen: subtract c — similar to a-b
    ("b+c",  lambda a, b, c: b + c),   # unseen: add two others
]


# -------------------------------------------------------------------
# Datasets
# -------------------------------------------------------------------

class MultiOpDataset(Dataset):
    """
    Interleaves all provided operations uniformly.
    Each sample: (x, op_id, y)  where y = ops[op_id](a, b, c).
    """
    def __init__(self, n_samples, ops, seed=0, value_range=(-10, 10)):
        rng = random.Random(seed)
        self.data = []
        n_ops = len(ops)
        for i in range(n_samples):
            a = rng.randint(*value_range)
            b = rng.randint(*value_range)
            c = rng.randint(*value_range)
            op_id  = i % n_ops
            _, fn  = ops[op_id]
            x      = torch.tensor([a, b, c], dtype=torch.float32)
            y      = torch.tensor([float(fn(a, b, c))], dtype=torch.float32)
            self.data.append((x, op_id, y))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i]


class SingleOpDataset(Dataset):
    """Single fixed operation — used to train/evaluate one customer in isolation."""
    def __init__(self, n_samples, op_fn, op_id, seed=0, value_range=(-10, 10)):
        rng = random.Random(seed)
        self.data = []
        for _ in range(n_samples):
            a = rng.randint(*value_range)
            b = rng.randint(*value_range)
            c = rng.randint(*value_range)
            x = torch.tensor([a, b, c], dtype=torch.float32)
            y = torch.tensor([float(op_fn(a, b, c))], dtype=torch.float32)
            self.data.append((x, torch.tensor(op_id), y))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i]


# -------------------------------------------------------------------
# Model
# -------------------------------------------------------------------

class KnowledgeClerk(nn.Module):
    """
    N_SLOTS independent computation heads.

    Each head is a small MLP: (a, b, c) -> scalar value.
    Each head also has a learned key: the "name" of what it computes.
    No label specifies which head handles which operation — that emerges
    from the joint training signal with the customers.
    """
    def __init__(self, n_slots=N_SLOTS, x_dim=3, key_dim=KEY_DIM, hidden=HIDDEN_DIM):
        super().__init__()
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(x_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, 1),
            )
            for _ in range(n_slots)
        ])
        self.slot_keys = nn.Embedding(n_slots, key_dim)
        self.register_buffer('slot_ids', torch.arange(n_slots))

    def forward(self, x):
        B    = x.size(0)
        keys = self.slot_keys(self.slot_ids)            # [N, key_dim]
        keys = keys.unsqueeze(0).expand(B, -1, -1)     # [B, N, key_dim]
        vals = torch.stack([h(x) for h in self.heads], dim=1)  # [B, N, 1]
        return keys, vals


class CustomerModel(nn.Module):
    """
    Maps an operation id to a query vector.
    Trained to produce the query that matches the clerk's key for the
    slot that already computes the right answer.
    """
    def __init__(self, n_ops, key_dim=KEY_DIM):
        super().__init__()
        self.embed = nn.Embedding(n_ops, key_dim)

    def forward(self, op_id):
        return self.embed(op_id)   # [B, key_dim]


class KnowledgeSystem(nn.Module):
    def __init__(self, n_customers):
        super().__init__()
        self.clerk    = KnowledgeClerk()
        self.customer = CustomerModel(n_customers)

    def forward(self, x, op_id):
        keys, vals = self.clerk(x)          # [B, N, D], [B, N, 1]
        query      = self.customer(op_id)   # [B, D]
        D      = query.size(-1)
        scores = torch.bmm(keys, query.unsqueeze(-1)).squeeze(-1) / (D ** 0.5)  # [B, N]
        attn   = torch.softmax(scores, dim=-1)                                   # [B, N]
        output = (attn.unsqueeze(-1) * vals).sum(dim=1)                          # [B, 1]
        return output, attn


# -------------------------------------------------------------------
# Training utilities
# -------------------------------------------------------------------

loss_fn = nn.MSELoss()


def train_epoch(model, loader, opt):
    model.train()
    total = 0.0
    for x, op_id, y in loader:
        x, op_id, y = x.to(device), op_id.to(device), y.to(device)
        opt.zero_grad()
        pred, _ = model(x, op_id)
        loss = loss_fn(pred, y)
        loss.backward()
        opt.step()
        total += loss.item() * x.size(0)
    return total / len(loader.dataset)


def eval_epoch(model, loader):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for x, op_id, y in loader:
            x, op_id, y = x.to(device), op_id.to(device), y.to(device)
            pred, _ = model(x, op_id)
            loss = loss_fn(pred, y)
            total += loss.item() * x.size(0)
    return total / len(loader.dataset)


def sanity_check_op(model, local_op_id, op_name, op_fn):
    """Show predictions and per-slot attention for 3 sample inputs."""
    model.eval()
    samples = [(3, 7, -2), (5, 1, 9), (-4, 6, 2)]
    op_t    = torch.tensor([local_op_id], device=device)
    print(f"  [{op_name}]")
    with torch.no_grad():
        for (a, b, c) in samples:
            x      = torch.tensor([[a, b, c]], dtype=torch.float32, device=device)
            pred, attn = model(x, op_t)
            target = op_fn(a, b, c)
            attn_str = "  ".join(f"s{i}={attn[0, i]:.2f}" for i in range(N_SLOTS))
            print(f"    ({a:+3},{b:+3},{c:+3}) target={target:+5}  "
                  f"pred={pred.item():+6.2f}  attn: [{attn_str}]")


# -------------------------------------------------------------------
# Phase 1 — Co-train clerk + customers on all training ops
# -------------------------------------------------------------------

print("\n" + "="*60)
print("PHASE 1 — Co-train clerk + customers")
print("="*60)
for i, (name, _) in enumerate(TRAIN_OPS):
    print(f"  op {i}: {name}")

N_TOTAL_TRAIN = len(TRAIN_OPS) * 8000
N_TOTAL_VAL   = len(TRAIN_OPS) * 2000

train_ds  = MultiOpDataset(N_TOTAL_TRAIN, TRAIN_OPS, seed=0)
val_ds    = MultiOpDataset(N_TOTAL_VAL,   TRAIN_OPS, seed=1)
train_ldr = DataLoader(train_ds, batch_size=128, shuffle=True)
val_ldr   = DataLoader(val_ds,   batch_size=128, shuffle=False)

model = KnowledgeSystem(n_customers=len(TRAIN_OPS)).to(device)
opt   = optim.Adam(model.parameters(), lr=1e-3)

phase1_best = float('inf')
for epoch in range(30):
    tr = train_epoch(model, train_ldr, opt)
    va = eval_epoch(model, val_ldr)
    if va < phase1_best:
        phase1_best = va
    print(f"  Epoch {epoch+1:02d} | train={tr:.4f} | val={va:.4f}")

print("\nPhase 1 sanity checks (clerk+customer co-trained):")
for i, (name, fn) in enumerate(TRAIN_OPS):
    sanity_check_op(model, i, name, fn)


# -------------------------------------------------------------------
# Clerk introspection: what did each slot learn to compute?
# -------------------------------------------------------------------

print("\n" + "="*60)
print("CLERK SELF-ORGANISATION — slot outputs vs known operations")
print("="*60)

model.eval()
with torch.no_grad():
    test_inputs = [(3, 7, -2), (5, 1, 9), (-4, 6, 2)]
    header = f"{'x':>14}  " + "  ".join(f"slot{i}" for i in range(N_SLOTS))
    print(f"\n  {header}")

    for (a, b, c) in test_inputs:
        x_t = torch.tensor([[a, b, c]], dtype=torch.float32, device=device)
        _, vals = model.clerk(x_t)
        slot_vals = vals[0, :, 0].cpu()
        row = "  ".join(f"{slot_vals[i]:+7.2f}" for i in range(N_SLOTS))
        print(f"  ({a:+3},{b:+3},{c:+3})  {row}")

    print(f"\n  True values for x=(3,7,-2):")
    a, b, c = 3, 7, -2
    for name, fn in TRAIN_OPS + TEST_OPS:
        print(f"    {name} = {fn(a,b,c):+5}")

    print(f"\n  Slot-key cosine similarities (lower = more orthogonal):")
    keys      = model.clerk.slot_keys.weight
    keys_norm = keys / keys.norm(dim=-1, keepdim=True)
    for i in range(N_SLOTS):
        for j in range(i + 1, N_SLOTS):
            cos = (keys_norm[i] @ keys_norm[j]).item()
            print(f"    slot {i} vs slot {j}: {cos:+.4f}")


# -------------------------------------------------------------------
# Phase 2 — Freeze clerk, train new customers for unseen ops
# -------------------------------------------------------------------

print("\n" + "="*60)
print("PHASE 2 — Freeze clerk, new customers for UNSEEN ops")
print("="*60)
for name, _ in TEST_OPS:
    print(f"  {name}  (clerk never computed this during Phase 1)")

for param in model.clerk.parameters():
    param.requires_grad = False

print("\n  Clerk is frozen.  New customers only learn their query vector.")
print("  If an existing slot happens to compute the right answer, the")
print("  customer will learn to point its query at that slot's key.\n")


def train_new_customer(op_name, op_fn):
    print(f"--- New customer: {op_name} ---")
    model.customer = CustomerModel(n_ops=1).to(device)
    cust_opt = optim.Adam(model.customer.parameters(), lr=1e-3)

    ldr_train = DataLoader(SingleOpDataset(8000, op_fn, op_id=0, seed=2),  batch_size=64, shuffle=True)
    ldr_val   = DataLoader(SingleOpDataset(2000, op_fn, op_id=0, seed=3),  batch_size=64, shuffle=False)

    best_val = float('inf')
    for epoch in range(20):
        tr = train_epoch(model, ldr_train, cust_opt)
        va = eval_epoch(model, ldr_val)
        if va < best_val:
            best_val = va
        print(f"  Epoch {epoch+1:02d} | train={tr:.4f} | val={va:.4f}")

    sanity_check_op(model, 0, op_name, op_fn)
    return best_val


results_phase2 = {}
for name, fn in TEST_OPS:
    results_phase2[name] = train_new_customer(name, fn)
    print()


# -------------------------------------------------------------------
# Query alignment: which slot does each new customer converge to?
# -------------------------------------------------------------------

print("\n" + "="*60)
print("QUERY ALIGNMENT — which slot does each customer point to?")
print("="*60)

model.eval()
with torch.no_grad():
    keys      = model.clerk.slot_keys.weight   # [N_SLOTS, key_dim]
    keys_norm = keys / keys.norm(dim=-1, keepdim=True)

    # Check Phase 1 customers (preserved in first model.customer was replaced)
    # Re-build from final Phase 1 model isn't available here since we've swapped
    # customer out.  Show the last test customer's alignment instead.
    print("\n  Last new customer query alignment to clerk slot-keys:")
    q      = model.customer.embed.weight[0]   # the single test op query
    q_norm = q / q.norm()
    for i in range(N_SLOTS):
        cos = (q_norm @ keys_norm[i]).item()
        print(f"    slot {i}: cosine = {cos:+.4f}")


# -------------------------------------------------------------------
# Summary
# -------------------------------------------------------------------

print("\n" + "="*60)
print("SUMMARY")
print("="*60)
print(f"\n  Phase 1 best val MSE (avg over all {len(TRAIN_OPS)} ops): {phase1_best:.4f}")
print(f"\n  Phase 2 — new customers, clerk frozen:")
for name, mse in results_phase2.items():
    print(f"    {name}: best val MSE = {mse:.4f}  <- unseen op, new customer only")
print()
print("  The clerk's computation slots are a fixed knowledge vocabulary.")
print("  Each new customer needs only ONE learned vector (its query)")
print("  to access the right computation from the frozen clerk.")
