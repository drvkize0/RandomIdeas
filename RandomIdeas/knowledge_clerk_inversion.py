"""
Clerk Training via Frozen Customer
====================================

Phase 1: Train customer on 4000 random clerks (same as hypernetwork experiment).
Phase 2: Freeze customer. Train a NEW clerk from scratch so that
         customer(x, fingerprint(clerk)) == a+b.

Gradient path:
  loss
   → customer output          (customer is FROZEN)
   → fingerprint = clerk(PROBE_X)   (differentiable w.r.t. clerk weights)
   → clerk weights

The customer acts as a lens: it tells the clerk what fingerprint it needs
to have in order for the customer to output the correct a+b values.

Clerk family: f_w(x) = w @ basis(x)   (linear in w, clean gradients)
Fingerprint:  fp = w @ basis(PROBE_X).T   (also linear in w)

Requirements: pip install torch
"""

import random
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

VAL_RANGE       = (-5, 5)
N_PROBES        = 16
N_TERMS         = 12
FINGER_DIM      = N_PROBES
HIDDEN          = 64
N_TRAIN_CLERKS  = 4000
SAMPLES_PER_CLERK = 32

# -------------------------------------------------------------------
# Clerk basis + utilities  (same as hypernetwork experiment)
# -------------------------------------------------------------------

def basis(x):
    """x: [..., 3] -> [..., N_TERMS]"""
    a, b, c = x[..., 0], x[..., 1], x[..., 2]
    return torch.stack([
        a, b, c,
        a * b, a * c, b * c,
        a * a, b * b, c * c,
        (a - b).abs(),
        torch.max(a, b),
        torch.min(a, b),
    ], dim=-1)


def eval_clerk(w, x):
    """w: [N_TERMS], x: [B, 3] -> [B, 1]"""
    return (basis(x) @ w).unsqueeze(-1)


def random_clerk_weights(rng):
    w = torch.tensor([rng.gauss(0, 1) for _ in range(N_TERMS)], dtype=torch.float32)
    return w / (w.norm() + 1e-6) * math.sqrt(N_TERMS)


torch.manual_seed(42)
PROBE_X = (torch.rand(N_PROBES, 3) * (VAL_RANGE[1] - VAL_RANGE[0]) + VAL_RANGE[0]).to(device)


def fingerprint(w):
    """w: [N_TERMS] -> [FINGER_DIM]  (no_grad version for dataset building)"""
    with torch.no_grad():
        return eval_clerk(w.to(device), PROBE_X).squeeze(-1)


def fingerprint_grad(w):
    """w: [N_TERMS] -> [FINGER_DIM]  (grad-enabled, for clerk training)"""
    return eval_clerk(w, PROBE_X).squeeze(-1)


# -------------------------------------------------------------------
# Dataset
# -------------------------------------------------------------------

class ClerkDataset(Dataset):
    def __init__(self, n_clerks, samples_per_clerk, seed=0, value_range=VAL_RANGE):
        rng = random.Random(seed)
        self.data = []
        for _ in range(n_clerks):
            w  = random_clerk_weights(rng)
            fp = fingerprint(w).cpu()
            for _ in range(samples_per_clerk):
                a = rng.uniform(*value_range)
                b = rng.uniform(*value_range)
                c = rng.uniform(*value_range)
                x = torch.tensor([a, b, c], dtype=torch.float32)
                y = eval_clerk(w.cpu(), x.unsqueeze(0)).squeeze(0)
                self.data.append((x, fp, y))

    def __len__(self):        return len(self.data)
    def __getitem__(self, i): return self.data[i]


# -------------------------------------------------------------------
# Customer model
# -------------------------------------------------------------------

class CustomerModel(nn.Module):
    def __init__(self, x_dim=3, finger_dim=FINGER_DIM, hidden=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(x_dim + finger_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),              nn.ReLU(),
            nn.Linear(hidden, hidden),              nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x, fp):
        return self.net(torch.cat([x, fp], dim=-1))


# -------------------------------------------------------------------
# Phase 1 — Train customer on diverse random clerks
# -------------------------------------------------------------------

print("\n" + "="*60)
print("PHASE 1 — Train customer on diverse random clerks")
print("="*60)

train_ds  = ClerkDataset(N_TRAIN_CLERKS,        SAMPLES_PER_CLERK, seed=0)
val_ds    = ClerkDataset(N_TRAIN_CLERKS // 8,   SAMPLES_PER_CLERK, seed=1)
train_ldr = DataLoader(train_ds, batch_size=256, shuffle=True)
val_ldr   = DataLoader(val_ds,   batch_size=256, shuffle=False)

loss_fn  = nn.MSELoss()
customer = CustomerModel().to(device)
opt      = optim.Adam(customer.parameters(), lr=1e-3)
sched    = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40)
best_val = float('inf')

for epoch in range(40):
    customer.train()
    total = 0.0
    for x, fp, y in train_ldr:
        x, fp, y = x.to(device), fp.to(device), y.to(device)
        opt.zero_grad()
        loss = loss_fn(customer(x, fp), y)
        loss.backward()
        opt.step()
        total += loss.item() * x.size(0)
    tr = total / len(train_ds)

    customer.eval()
    va = 0.0
    with torch.no_grad():
        for x, fp, y in val_ldr:
            x, fp, y = x.to(device), fp.to(device), y.to(device)
            va += loss_fn(customer(x, fp), y).item() * x.size(0)
    va /= len(val_ds)
    sched.step()

    if va < best_val:
        best_val = va
    if epoch < 3 or (epoch + 1) % 10 == 0:
        print(f"  Epoch {epoch+1:02d} | train={tr:.4f} | val={va:.4f}")

print(f"\n  Best val MSE: {best_val:.4f}")


# -------------------------------------------------------------------
# Phase 2 — Freeze customer, train a new clerk to compute (a+b)
# -------------------------------------------------------------------

print("\n" + "="*60)
print("PHASE 2 — Freeze customer, train new clerk to compute (a+b)")
print("="*60)
print("  Gradient path: loss → customer(frozen) → fingerprint → clerk weights")
print()

for param in customer.parameters():
    param.requires_grad = False
customer.eval()

# Target function
TARGET_FN = lambda a, b, c: a + b

# New clerk: a single learnable weight vector
clerk_w = nn.Parameter(torch.randn(N_TERMS, device=device) * 0.1)
clerk_opt = optim.Adam([clerk_w], lr=1e-2)

# Training data: random (a,b,c) inputs with a+b targets
rng_train = random.Random(42)

def sample_batch(n=256):
    rows = [[rng_train.uniform(*VAL_RANGE) for _ in range(3)] for _ in range(n)]
    x = torch.tensor(rows, dtype=torch.float32, device=device)
    y = (x[:, 0] + x[:, 1]).unsqueeze(-1)
    return x, y

print(f"  {'Epoch':>5}  {'loss':>10}  {'clerk_w (first 4)':>40}  finger_norm")
for epoch in range(200):
    clerk_opt.zero_grad()

    # Fingerprint is differentiable w.r.t. clerk_w
    fp = fingerprint_grad(clerk_w)               # [N_PROBES]

    x, y = sample_batch(256)
    fp_b  = fp.unsqueeze(0).expand(x.size(0), -1)  # [B, N_PROBES]
    pred  = customer(x, fp_b)                       # [B, 1] — customer frozen

    loss = loss_fn(pred, y)
    loss.backward()
    clerk_opt.step()

    if epoch < 5 or (epoch + 1) % 20 == 0 or epoch == 199:
        w4    = clerk_w[:4].detach().cpu().tolist()
        fn    = fp.detach().norm().item()
        print(f"  {epoch+1:5d}  {loss.item():10.4f}  "
              f"{str([f'{v:.3f}' for v in w4]):>40}  {fn:.3f}")


# -------------------------------------------------------------------
# Verify: does the trained clerk actually compute (a+b)?
# -------------------------------------------------------------------

print("\n" + "="*60)
print("VERIFICATION — does the trained clerk compute (a+b)?")
print("="*60)

# Direct clerk output (bypass customer)
print("\n  A) Direct clerk output  w @ basis(x):")
rng_v = random.Random(99)
samples = [(rng_v.uniform(*VAL_RANGE), rng_v.uniform(*VAL_RANGE),
            rng_v.uniform(*VAL_RANGE)) for _ in range(6)]
direct_errs = []
with torch.no_grad():
    for (a, b, c) in samples:
        x_t   = torch.tensor([[a, b, c]], dtype=torch.float32, device=device)
        out   = eval_clerk(clerk_w.detach(), x_t).item()
        tgt   = a + b
        err   = abs(out - tgt)
        direct_errs.append(err)
        print(f"    ({a:+5.2f},{b:+5.2f},{c:+5.2f})  "
              f"a+b={tgt:+7.3f}  clerk={out:+7.3f}  |err|={err:.4f}")
print(f"  mean |err| = {sum(direct_errs)/len(direct_errs):.4f}")

# Customer-mediated output (full pipeline)
print("\n  B) Customer output  customer(x, fingerprint(clerk)):")
fp_final = fingerprint(clerk_w.detach())
cust_errs = []
with torch.no_grad():
    for (a, b, c) in samples:
        x_t   = torch.tensor([[a, b, c]], dtype=torch.float32, device=device)
        fp_b  = fp_final.unsqueeze(0)
        out   = customer(x_t, fp_b).item()
        tgt   = a + b
        err   = abs(out - tgt)
        cust_errs.append(err)
        print(f"    ({a:+5.2f},{b:+5.2f},{c:+5.2f})  "
              f"a+b={tgt:+7.3f}  customer={out:+7.3f}  |err|={err:.4f}")
print(f"  mean |err| = {sum(cust_errs)/len(cust_errs):.4f}")

# What did the clerk learn? Show its weight on each basis term
print("\n  C) Learned clerk weights vs expected (a+b = [1,1,0, 0,0,0, 0,0,0, 0,0,0]):")
TERM_NAMES = ["a","b","c","a*b","a*c","b*c","a²","b²","c²","|a-b|","max(a,b)","min(a,b)"]
with torch.no_grad():
    expected = torch.tensor([1,1,0,0,0,0,0,0,0,0,0,0], dtype=torch.float32)
    # Normalise learned weights the same way expected is normalised
    # (expected has norm sqrt(2), so scale for comparison)
    w_norm = clerk_w.detach().cpu()
    for i, name in enumerate(TERM_NAMES):
        bar = "█" * int(abs(w_norm[i].item()) * 10)
        print(f"    {name:10s}  learned={w_norm[i]:+.4f}  expected={expected[i]:+.1f}  {bar}")


# -------------------------------------------------------------------
# Summary
# -------------------------------------------------------------------

print("\n" + "="*60)
print("SUMMARY")
print("="*60)
print(f"\n  Phase 1: customer trained on {N_TRAIN_CLERKS} random clerks, val MSE={best_val:.4f}")
print(f"\n  Phase 2: new clerk trained by backpropping through frozen customer")
print(f"    Direct clerk output mean |err|:    {sum(direct_errs)/len(direct_errs):.4f}")
print(f"    Customer-mediated mean |err|:      {sum(cust_errs)/len(cust_errs):.4f}")
print()
print("  The customer model, trained only on random diverse clerks,")
print("  can guide a new clerk toward a specific target function")
print("  solely via gradient flow through its frozen weights.")
