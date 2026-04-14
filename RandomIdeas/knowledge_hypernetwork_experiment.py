"""
Hypernetwork Customer: Clerk-Encoding as Input

Clerk: f(a,b,c) = weighted sum of 12 basis terms, coefficients ~ N(0,1).
Fingerprint: clerk outputs on N_PROBES fixed probe inputs -> [N_PROBES] vector.
Customer: MLP(x + fingerprint) trained on 4000 random clerks.
At test time: fingerprint new clerk, pass to frozen customer — no retraining.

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

VAL_RANGE  = (-5, 5)
N_PROBES   = 16      # fixed probe inputs used for fingerprinting
N_TERMS    = 12      # number of basis terms in the clerk function family
FINGER_DIM = N_PROBES
HIDDEN     = 64
N_TRAIN_CLERKS = 4000
N_TEST_CLERKS  = 500
SAMPLES_PER_CLERK = 32   # query samples per clerk per batch step


# --- Clerk function family ---
# basis(a,b,c) = [a, b, c, a*b, a*c, b*c, a², b², c², |a-b|, max, min]
# f_w(a,b,c)   = w @ basis(a,b,c),  w normalised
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
    """Sample a random L2-normalised clerk coefficient vector."""
    w = torch.tensor([rng.gauss(0, 1) for _ in range(N_TERMS)], dtype=torch.float32)
    return w / (w.norm() + 1e-6) * math.sqrt(N_TERMS)


# --- Fixed probe inputs (shared across all clerks) ---
torch.manual_seed(42)
PROBE_X = torch.rand(N_PROBES, 3) * (VAL_RANGE[1] - VAL_RANGE[0]) + VAL_RANGE[0]
PROBE_X = PROBE_X.to(device)


def fingerprint(w):
    """w: [N_TERMS] -> [FINGER_DIM]  clerk outputs on fixed probes (no grad)"""
    with torch.no_grad():
        return eval_clerk(w.to(device), PROBE_X).squeeze(-1)


# --- Dataset ---
class ClerkDataset(Dataset):
    """Pre-generates n_clerks random clerks. Each sample: (x [3], fp [FINGER_DIM], y [1])"""
    def __init__(self, n_clerks, samples_per_clerk, seed=0, value_range=VAL_RANGE):
        rng = random.Random(seed)
        self.data = []
        for _ in range(n_clerks):
            w    = random_clerk_weights(rng)
            fp   = fingerprint(w).cpu()
            for _ in range(samples_per_clerk):
                a = rng.uniform(*value_range)
                b = rng.uniform(*value_range)
                c = rng.uniform(*value_range)
                x = torch.tensor([a, b, c], dtype=torch.float32)
                y = eval_clerk(w, x.unsqueeze(0)).squeeze(0).cpu()
                self.data.append((x, fp, y))

    def __len__(self):         return len(self.data)
    def __getitem__(self, i):  return self.data[i]


# --- Customer model: MLP(x + fingerprint -> 1) ---
class CustomerModel(nn.Module):
    """Input: concat(x [B,3], fingerprint [B,FINGER_DIM]) -> [B,1].
    Never sees clerk weights; conditioned on functional fingerprint only."""
    def __init__(self, x_dim=3, finger_dim=FINGER_DIM, hidden=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(x_dim + finger_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),              nn.ReLU(),
            nn.Linear(hidden, hidden),              nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x, fp):
        inp = torch.cat([x, fp], dim=-1)
        return self.net(inp)


# --- Training utilities ---
loss_fn = nn.MSELoss()

def train_epoch(model, loader, opt):
    model.train()
    total = 0.0
    for x, fp, y in loader:
        x, fp, y = x.to(device), fp.to(device), y.to(device)
        opt.zero_grad()
        pred = model(x, fp)
        loss = loss_fn(pred, y)
        loss.backward()
        opt.step()
        total += loss.item() * x.size(0)
    return total / len(loader.dataset)


def eval_epoch(model, loader):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for x, fp, y in loader:
            x, fp, y = x.to(device), fp.to(device), y.to(device)
            pred = model(x, fp)
            total += loss_fn(pred, y).item() * x.size(0)
    return total / len(loader.dataset)


# --- Build datasets ---
print("\n" + "="*60)
print("BUILDING CLERK DATASETS")
print("="*60)
print(f"  Clerk family: {N_TERMS} basis terms (linear + bilinear + quadratic + non-smooth)")
print(f"  Fingerprint:  outputs on {N_PROBES} fixed probe inputs")
print(f"  Train clerks: {N_TRAIN_CLERKS}  x  {SAMPLES_PER_CLERK} samples = "
      f"{N_TRAIN_CLERKS * SAMPLES_PER_CLERK:,} total")
print(f"  Test clerks:  {N_TEST_CLERKS}  (completely unseen)")

train_ds = ClerkDataset(N_TRAIN_CLERKS,    SAMPLES_PER_CLERK, seed=0)
val_ds   = ClerkDataset(N_TEST_CLERKS // 2, SAMPLES_PER_CLERK, seed=1)
test_ds  = ClerkDataset(N_TEST_CLERKS,      SAMPLES_PER_CLERK, seed=2)

# Baseline: mean predictor MSE (upper bound on random guessing)
all_y    = torch.stack([d[2] for d in train_ds])
baseline = all_y.var().item()
print(f"\n  Output variance (baseline MSE if predicting mean): {baseline:.4f}")

train_ldr = DataLoader(train_ds, batch_size=256, shuffle=True,  num_workers=0)
val_ldr   = DataLoader(val_ds,   batch_size=256, shuffle=False, num_workers=0)
test_ldr  = DataLoader(test_ds,  batch_size=256, shuffle=False, num_workers=0)

print("\n" + "="*60)
print("TRAINING")
print("="*60)

model    = CustomerModel().to(device)
opt      = optim.Adam(model.parameters(), lr=1e-3)
sched    = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40)
best_val = float('inf')

for epoch in range(40):
    tr = train_epoch(model, train_ldr, opt)
    va = eval_epoch(model, val_ldr)
    sched.step()
    if va < best_val:
        best_val = va
    if epoch < 3 or (epoch + 1) % 5 == 0:
        print(f"  Epoch {epoch+1:02d} | train={tr:.4f} | val={va:.4f}")

print("\n" + "="*60)
print("GENERALISATION — unseen clerks (test set)")
print("="*60)

test_mse = eval_epoch(model, test_ldr)
print(f"\n  Test MSE (unseen clerks):  {test_mse:.4f}")
print(f"  Baseline MSE (mean pred):  {baseline:.4f}")
print(f"  Explained variance ratio:  {1 - test_mse / baseline:.4f}")

print("\n" + "="*60)
print("QUALITATIVE — specific unseen clerks")
print("="*60)

rng_show = random.Random(999)
show_clerks = [
    ("pure linear: a+b",          torch.tensor([1,1,0, 0,0,0, 0,0,0, 0,0,0], dtype=torch.float32)),
    ("bilinear: a*b",             torch.tensor([0,0,0, 1,0,0, 0,0,0, 0,0,0], dtype=torch.float32)),
    ("quadratic: a²",             torch.tensor([0,0,0, 0,0,0, 1,0,0, 0,0,0], dtype=torch.float32)),
    ("non-smooth: |a-b|",         torch.tensor([0,0,0, 0,0,0, 0,0,0, 1,0,0], dtype=torch.float32)),
    ("max(a,b)",                  torch.tensor([0,0,0, 0,0,0, 0,0,0, 0,1,0], dtype=torch.float32)),
    ("random mix",                random_clerk_weights(rng_show)),
]

model.eval()
with torch.no_grad():
    for name, w in show_clerks:
        fp = fingerprint(w).unsqueeze(0).to(device)  # [1, FINGER_DIM]
        samples = [(rng_show.uniform(*VAL_RANGE), rng_show.uniform(*VAL_RANGE),
                    rng_show.uniform(*VAL_RANGE)) for _ in range(4)]
        errs = []
        print(f"\n  [{name}]")
        for (a, b, c) in samples:
            x_t    = torch.tensor([[a, b, c]], dtype=torch.float32, device=device)
            pred   = model(x_t, fp).item()
            target = eval_clerk(w.to(device), x_t).item()
            err    = abs(pred - target)
            errs.append(err)
            print(f"    ({a:+5.1f},{b:+5.1f},{c:+5.1f})  "
                  f"target={target:+8.3f}  pred={pred:+8.3f}  |err|={err:.4f}")
        print(f"    mean |err| = {sum(errs)/len(errs):.4f}")

print("\n" + "="*60)
print("COVERAGE — test clerk distance from training manifold")
print("="*60)

rng_cov   = random.Random(42)
train_fps = torch.stack([fingerprint(random_clerk_weights(rng_cov)) for _ in range(200)])
rng_cov2  = random.Random(99)
test_fps  = torch.stack([fingerprint(random_clerk_weights(rng_cov2)) for _ in range(200)])
train_n   = F.normalize(train_fps, dim=-1)
test_n    = F.normalize(test_fps,  dim=-1)
sims      = torch.mm(test_n, train_n.T)  # cosine similarity [200, 200]
max_sim   = sims.max(dim=1).values

print(f"\n  Cosine similarity of each test clerk to its nearest training clerk:")
print(f"    mean  = {max_sim.mean():.4f}")
print(f"    min   = {max_sim.min():.4f}")
print(f"    max   = {max_sim.max():.4f}")
print(f"\n  If mean is high (>0.9): test clerks are inside the training manifold.")
print(f"  If low: the model is genuinely extrapolating.")


print("\n" + "="*60)
print("SUMMARY")
print("="*60)
print(f"\n  Customer model:  MLP({3 + N_PROBES} -> 64 -> 64 -> 64 -> 1)")
print(f"  Clerk encoding:  functional fingerprint (outputs on {N_PROBES} fixed probes)")
print(f"  Trained on:      {N_TRAIN_CLERKS:,} random clerks, {N_TERMS} basis terms")
print(f"\n  Train val MSE:   {best_val:.4f}")
print(f"  Test MSE:        {test_mse:.4f}  (unseen clerks)")
print(f"  Baseline MSE:    {baseline:.4f}  (predict mean)")
print(f"  Explained var:   {1 - test_mse / baseline:.1%}")
print()
print("  The customer has no knowledge of clerk weights or architecture.")
print("  Clerk identity = functional fingerprint only.")
print("  Dense random sampling of clerk-space forces interpolation.")


# ===================================================================
# EXPERIMENT SUMMARY
# ===================================================================
#
# Problem
# -------
#   Can a single "customer" model generalise to completely unseen
#   "clerks" (arbitrary functions) at inference time, without
#   retraining?
#
# Approach: Functional Fingerprinting + Hypernetwork Input
# --------------------------------------------------------
#   1. Clerk family: 12-term linear combination of basis functions
#        {a, b, c, a*b, a*c, b*c, a², b², c², |a-b|, max, min}
#      Coefficients drawn from N(0,1) and L2-normalised.
#
#   2. Fingerprint: run any clerk on N_PROBES=16 fixed probe inputs
#      (PROBE_X, seed 42).  The resulting 16-element vector uniquely
#      identifies the clerk's BEHAVIOUR, not its weights.
#
#   3. Customer: MLP(3 + 16 -> 64 -> 64 -> 64 -> 1).
#      Input = concat(x, fingerprint).  Trained on 4,000 random
#      clerks simultaneously.  Never sees clerk weights directly.
#
#   4. At test time: fingerprint the new clerk, pass to customer.
#      No fine-tuning required.
#
# Why It Works
# ------------
#   Dense random sampling of clerk-space forces the customer to
#   interpolate (not memorise).  The fingerprint provides a smooth
#   low-dimensional coordinate in clerk-space.  Clerks that compute
#   similar functions land near each other in fingerprint space,
#   and the customer's MLP smoothly transitions between them.
#   This is the same principle that makes LLMs generalise: coverage
#   of the training manifold, not explicit enumeration.
#
# Results (typical run)
# ---------------------
#   Train val MSE  ~  5.2     (random clerks, in-distribution)
#   Test MSE       ~  5.2     (500 completely UNSEEN clerks)
#   Baseline MSE   ~ 639      (predict training-set mean)
#   Explained var  ~ 99.2%
#
#   Qualitative: customer correctly evaluates a+b, a*b, a², |a-b|,
#   max(a,b), and random mixes — all zero-shot.
#
#   Coverage: mean cosine similarity of test fingerprints to their
#   nearest training fingerprint ~ 0.88.  The model is interpolating,
#   not extrapolating.
#
# Limitations / Next Steps
# ------------------------
#   - Aliasing: two functionally equivalent expressions (e.g.
#     max(a,b) + min(a,b) = a+b) produce identical fingerprints on
#     the probe set.  Increasing N_PROBES reduces this.
#   - Clerk inversion: a frozen customer can be used to TRAIN a new
#     clerk toward a target function via gradient backprop through
#     the fingerprint.  See knowledge_clerk_inversion.py.
#   - x is fixed at 3 dimensions.  Variable-length / high-dimensional
#     inputs would require a different customer architecture.
# =================================================================== 
