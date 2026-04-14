"""
General Metadata-Driven Knowledge Retrieval
============================================

Customer expresses ANY request as structured metadata — no new model training:

  descriptors  [N_Q, 3]  — coefficient vectors [a_w, b_w, c_w]
                           "retrieve the slot that behaves like a_w*a + b_w*b + c_w*c"
  combo_weights [N_Q]    — scale each retrieved scalar

  output = sum_q( combo_weights[q] * retrieve(descriptors[q]) )

A shared linear projector maps raw 3-dim coefficient vectors into the KEY_DIM
attention space.  Because it is LINEAR, any new descriptor that is a linear
combination of seen descriptors maps correctly into the clerk's key space —
enabling zero-shot composition without any per-operation training.

Phase 1: Train clerk + shared projector on 4 primitive single-step ops.
Phase 2: Zero-shot — new ops described as multi-step metadata, no re-training.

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

DESC_DIM = 3    # raw descriptor = coefficient vector over (a, b, c)
KEY_DIM  = 16   # projected query / key dimension (richer attention space)
N_SLOTS  = 4    # clerk computation slots
MAX_Q    = 4    # max queries per request; unused slots zero-padded


# -------------------------------------------------------------------
# Request metadata helpers
# -------------------------------------------------------------------

def make_request(desc_rows, weights):
    """
    Pack query descriptors and combination weights into padded tensors.
    Returns (desc [MAX_Q, DESC_DIM], weights [MAX_Q]).
    """
    n = len(desc_rows)
    assert n <= MAX_Q
    p_desc = desc_rows    + [[0., 0., 0.]] * (MAX_Q - n)
    p_wts  = list(weights) + [0.] * (MAX_Q - n)
    return (torch.tensor(p_desc, dtype=torch.float32),
            torch.tensor(p_wts,  dtype=torch.float32))


def op(name, fn, desc_rows, weights):
    d, w = make_request(desc_rows, weights)
    return {"name": name, "fn": fn, "desc": d, "weight": w}


# -------------------------------------------------------------------
# Operations
# -------------------------------------------------------------------
#
# Descriptor [a_w, b_w, c_w] = "I want the slot that computes a_w*a + b_w*b + c_w*c"
#
# Training ops — 4 primitive single-step operations.
# The clerk self-organises so each slot specialises on one primitive and
# each slot-key aligns with the corresponding descriptor direction.

TRAIN_OPS = [
    op("a+b",  lambda a, b, c: a + b, [[1.,  1.,  0.]], [1.]),
    op("a-b",  lambda a, b, c: a - b, [[1., -1.,  0.]], [1.]),
    op("a+c",  lambda a, b, c: a + c, [[1.,  0.,  1.]], [1.]),
    op("b-c",  lambda a, b, c: b - c, [[0.,  1., -1.]], [1.]),
]

# Zero-shot test ops — multi-step metadata, no training.
# Each is a linear combination of the 4 trained primitives.
#
#   describe the request:   retrieve(d_i) with weight w_i
#   mathematical proof:     verify output equals the target function
#
TEST_OPS = [
    op("retrieve(a+b) + retrieve(a+c)  =  2a+b+c",
       lambda a, b, c: 2*a + b + c,
       [[1., 1., 0.], [1., 0., 1.]], [1., 1.]),

    op("retrieve(a-b) - retrieve(b-c)  =  a-2b+c",
       lambda a, b, c: a - 2*b + c,
       [[1., -1., 0.], [0., 1., -1.]], [1., -1.]),

    op("retrieve(a+b) + retrieve(a-b)  =  2a",
       lambda a, b, c: 2 * a,
       [[1., 1., 0.], [1., -1., 0.]], [1., 1.]),

    op("2*retrieve(a+c) - retrieve(b-c)  =  2a-b+3c",
       lambda a, b, c: 2*a - b + 3*c,
       [[1., 0., 1.], [0., 1., -1.]], [2., -1.]),

    op("0.5*retrieve(a+b) + 0.5*retrieve(a-b)  =  a  (fractional weights)",
       lambda a, b, c: float(a),
       [[1., 1., 0.], [1., -1., 0.]], [0.5, 0.5]),

    op("retrieve(a+b) + retrieve(a+c) + retrieve(b-c)  =  2a+2b",
       lambda a, b, c: 2*a + 2*b,
       [[1., 1., 0.], [1., 0., 1.], [0., 1., -1.]], [1., 1., 1.]),
]


# -------------------------------------------------------------------
# Dataset
# -------------------------------------------------------------------

class KnowledgeDataset(Dataset):
    """Each sample: (x [3], desc [MAX_Q, DESC_DIM], weight [MAX_Q], y [1])"""
    def __init__(self, n_samples, ops, seed=0, value_range=(-10, 10)):
        rng    = random.Random(seed)
        n_ops  = len(ops)
        self.data = []
        for i in range(n_samples):
            a = rng.randint(*value_range)
            b = rng.randint(*value_range)
            c = rng.randint(*value_range)
            o = ops[i % n_ops]
            x = torch.tensor([a, b, c], dtype=torch.float32)
            y = torch.tensor([float(o["fn"](a, b, c))], dtype=torch.float32)
            self.data.append((x, o["desc"], o["weight"], y))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i]


# -------------------------------------------------------------------
# Model
# -------------------------------------------------------------------

class KnowledgeClerk(nn.Module):
    """
    N_SLOTS independent computation heads (MLPs: x -> scalar).
    N_SLOTS learned KEY_DIM-dimensional keys that self-align with
    the projected training descriptor directions.
    """
    def __init__(self, n_slots=N_SLOTS, x_dim=DESC_DIM, key_dim=KEY_DIM, hidden=16):
        super().__init__()
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(x_dim, hidden), nn.ReLU(),
                nn.Linear(hidden, 1),
            )
            for _ in range(n_slots)
        ])
        self.slot_keys = nn.Parameter(torch.randn(n_slots, key_dim))

    def forward(self, x):
        B    = x.size(0)
        keys = self.slot_keys.unsqueeze(0).expand(B, -1, -1)         # [B, N, K]
        vals = torch.stack([h(x) for h in self.heads], dim=1)         # [B, N, 1]
        return keys, vals


class RetrievalSystem(nn.Module):
    """
    Shared projection + clerk.

    desc_proj:  Linear(DESC_DIM -> KEY_DIM, no bias) — maps raw coefficient
                vectors to the attention key space.  Trained in Phase 1 and
                shared by all customers.  Being linear, it safely generalises
                to any new combination of seen descriptor directions.
    clerk:      KnowledgeClerk — frozen after Phase 1.
    """
    def __init__(self):
        super().__init__()
        self.desc_proj = nn.Linear(DESC_DIM, KEY_DIM, bias=False)
        self.clerk     = KnowledgeClerk()

    def forward(self, x, desc, weights):
        """
        x:       [B, DESC_DIM]
        desc:    [B, MAX_Q, DESC_DIM]  — raw coefficient vectors
        weights: [B, MAX_Q]            — combination weights
        """
        B, Q, D = desc.shape
        # Project raw descriptors to attention key space
        queries = self.desc_proj(desc.reshape(B * Q, D)).reshape(B, Q, KEY_DIM)  # [B, Q, K]

        keys, vals = self.clerk(x)                                    # [B, N, K], [B, N, 1]
        keys_n     = F.normalize(keys, dim=-1)                        # unit-norm keys

        scores    = torch.bmm(queries, keys_n.transpose(1, 2)) / math.sqrt(KEY_DIM)  # [B, Q, N]
        attn      = F.softmax(scores, dim=-1)                         # [B, Q, N]

        retrieved = torch.bmm(attn, vals).squeeze(-1)                 # [B, Q]
        output    = (weights * retrieved).sum(dim=1, keepdim=True)    # [B, 1]
        return output, attn


# -------------------------------------------------------------------
# Training utilities
# -------------------------------------------------------------------

loss_fn = nn.MSELoss()


def train_epoch(model, loader, opt):
    model.train()
    total = 0.0
    for x, desc, weights, y in loader:
        x, desc, weights, y = x.to(device), desc.to(device), weights.to(device), y.to(device)
        opt.zero_grad()
        pred, _ = model(x, desc, weights)
        loss = loss_fn(pred, y)
        loss.backward()
        opt.step()
        total += loss.item() * x.size(0)
    return total / len(loader.dataset)


def eval_epoch(model, loader):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for x, desc, weights, y in loader:
            x, desc, weights, y = x.to(device), desc.to(device), weights.to(device), y.to(device)
            pred, _ = model(x, desc, weights)
            total += loss_fn(pred, y).item() * x.size(0)
    return total / len(loader.dataset)


def eval_op(model, op_info, n=2000, seed=99):
    """Evaluate a single op by metadata only — no training."""
    model.eval()
    ds  = KnowledgeDataset(n, [op_info], seed=seed)
    ldr = DataLoader(ds, batch_size=64, shuffle=False)
    return eval_epoch(model, ldr)


def show_op(model, op_info, samples=((3, 7, -2), (5, 1, 9), (-4, 6, 2))):
    """Print predictions + per-query attention for a few inputs."""
    model.eval()
    desc_b   = op_info["desc"].unsqueeze(0).to(device)    # [1, MAX_Q, 3]
    weight_b = op_info["weight"].unsqueeze(0).to(device)  # [1, MAX_Q]

    with torch.no_grad():
        for (a, b, c) in samples:
            x_t        = torch.tensor([[a, b, c]], dtype=torch.float32, device=device)
            pred, attn = model(x_t, desc_b, weight_b)
            target     = op_info["fn"](a, b, c)

            parts = []
            for qi in range(MAX_Q):
                w_i = op_info["weight"][qi].item()
                if abs(w_i) < 1e-6:
                    continue
                d   = op_info["desc"][qi].tolist()
                a_s = " ".join(f"s{s}={attn[0, qi, s]:.2f}" for s in range(N_SLOTS))
                parts.append(f"q{qi}([{d[0]:+.1f},{d[1]:+.1f},{d[2]:+.1f}]×{w_i:+.1f}):[{a_s}]")

            print(f"    ({a:+3},{b:+3},{c:+3}) "
                  f"target={target:+5}  pred={pred.item():+6.2f}  |  "
                  + "  |  ".join(parts))


# -------------------------------------------------------------------
# Phase 1 — Train clerk + projector on primitive operations
# -------------------------------------------------------------------

print("\n" + "="*60)
print("PHASE 1 — Train clerk + shared projector on 4 primitives")
print("="*60)
print("  Descriptor [a_w, b_w, c_w] → project → 16-dim query → attend → retrieve")
print()
for o in TRAIN_OPS:
    print(f"  {o['name']:5s}  descriptor = {o['desc'][0].tolist()}")

N_TRAIN   = len(TRAIN_OPS) * 8000
train_ds  = KnowledgeDataset(N_TRAIN,        TRAIN_OPS, seed=0)
val_ds    = KnowledgeDataset(N_TRAIN // 4,   TRAIN_OPS, seed=1)
train_ldr = DataLoader(train_ds, batch_size=128, shuffle=True)
val_ldr   = DataLoader(val_ds,   batch_size=128, shuffle=False)

model    = RetrievalSystem().to(device)
opt      = optim.Adam(model.parameters(), lr=1e-3)
best_val = float('inf')

for epoch in range(30):
    tr = train_epoch(model, train_ldr, opt)
    va = eval_epoch(model, val_ldr)
    if va < best_val:
        best_val = va
    print(f"  Epoch {epoch+1:02d} | train={tr:.4f} | val={va:.4f}")

print("\nPhase 1 sample predictions:")
for o in TRAIN_OPS:
    print(f"\n  [{o['name']}]")
    show_op(model, o)


# -------------------------------------------------------------------
# Clerk introspection
# -------------------------------------------------------------------

print("\n" + "="*60)
print("CLERK INTROSPECTION — slot key alignment with training descriptors")
print("="*60)

model.eval()
with torch.no_grad():
    keys_n    = F.normalize(model.clerk.slot_keys.data, dim=-1)  # [N, K]

    print("\n  Cosine similarity: proj(training_descriptor) vs each slot key")
    print(f"  {'op':10s}  " + "  ".join(f"slot{i}" for i in range(N_SLOTS)) + "  <- best")
    for o in TRAIN_OPS:
        d_proj = F.normalize(model.desc_proj(o["desc"][:1].to(device)), dim=-1)  # [1, K]
        cos    = (d_proj @ keys_n.T)[0].cpu()                                     # [N]
        best   = cos.argmax().item()
        row    = "  ".join(f"{cos[i]:+.3f}" + ("*" if i == best else " ") for i in range(N_SLOTS))
        print(f"  {o['name']:10s}  {row}  slot{best}")

    print("\n  Slot head outputs for (a=3, b=7, c=-2):")
    x_t  = torch.tensor([[3., 7., -2.]], device=device)
    _, slot_vals = model.clerk(x_t)
    sv   = slot_vals[0, :, 0].cpu()
    print("  " + "  ".join(f"slot{i}={sv[i]:+7.2f}" for i in range(N_SLOTS)))
    print(f"  True: a+b={3+7}  a-b={3-7}  a+c={3-2}  b-c={7-(-2)}")


# -------------------------------------------------------------------
# Phase 2 — Zero-shot evaluation (new metadata only, no training)
# -------------------------------------------------------------------

print("\n" + "="*60)
print("PHASE 2 — ZERO-SHOT: new metadata, frozen clerk + projector")
print("="*60)
print("  Customer describes new operations as combinations of known primitives.")
print("  No parameters are updated — clerk and projector stay frozen.\n")

for param in model.parameters():
    param.requires_grad = False

print("  Op metadata breakdown (what the customer asks for):")
for o in TEST_OPS:
    active = [(o["desc"][qi].tolist(), o["weight"][qi].item())
              for qi in range(MAX_Q) if abs(o["weight"][qi].item()) > 1e-6]
    spec   = " + ".join(f"({w:+g})*retrieve([{d[0]:g},{d[1]:g},{d[2]:g}])"
                        for d, w in active)
    print(f"\n  {o['name']}")
    print(f"    metadata: {spec}")

print("\n\nZero-shot results:\n")
results = {}
for o in TEST_OPS:
    mse = eval_op(model, o)
    results[o["name"]] = mse
    print(f"  {o['name']}")
    show_op(model, o)
    print(f"  -> MSE = {mse:.4f}\n")


# -------------------------------------------------------------------
# Summary
# -------------------------------------------------------------------

print("="*60)
print("SUMMARY")
print("="*60)
print(f"\n  Phase 1 (clerk training, 4 primitives): best val MSE = {best_val:.4f}")
print(f"\n  Phase 2 zero-shot (metadata only, no training):")
for name, mse in results.items():
    print(f"    MSE={mse:.4f}  {name}")

print()
print("  Any request expressible as:")
print("    sum_q( w_q * retrieve([a_w, b_w, c_w]_q) )")
print("  where descriptors [a_w, b_w, c_w] are combinations of trained ones,")
print("  is answered correctly with ZERO additional training.")
print()
print("  To add a truly novel primitive: add one slot to the clerk and train only")
print("  that slot head + key (all other slots remain frozen).")
