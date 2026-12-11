# %% [markdown]
# # ESM-2 layer-wise probing, v2: homology-filtered benchmark, 8M / 35M / 150M, bootstrap, per-class errors, MLP check
#
# **Run:** Runtime → Change runtime type → **T4 GPU** → Save → Runtime → **Run all**. Takes about 25–40 min on a T4.
# At the end a file `outputs_v2.zip` downloads automatically (allow multiple downloads if asked).
#
# What changes from v1 (same probe idea, stronger evaluation):
# 1. **Train** on proteins from the NetSurfP-2.0 training set (`training_hhblits.csv`), **test** on all 432 unique CB513 proteins.
# 2. **Homology filter:** MMseqs2 removes every training protein with ≥25% identity (E ≤ 1e-3) to any CB513 protein.
# 3. Probe regularisation is **chosen on a development split** of training proteins, never on test proteins.
# 4. Models: ESM-2 8M, 35M and **150M** (150M probed at every third layer to fit in Colab RAM).
# 5. **Per-residue predictions saved**; **protein-level bootstrap** 95% CIs; **per-class** recall and segment-boundary errors;
#    a one-hidden-layer **MLP probe** at the peak and last layers as a capacity check.

# %% Settings
MODELS = {                                  # name -> probe every k-th layer
    "facebook/esm2_t6_8M_UR50D": 1,
    "facebook/esm2_t12_35M_UR50D": 1,
    "facebook/esm2_t30_150M_UR50D": 3,
}
SEEDS = [0, 1, 2]
N_TRAIN_PROTEINS = 800        # sampled per seed from the homology-filtered training pool
N_DEV_PROTEINS = 60          # development proteins (from the same pool, disjoint from train) to choose the probe penalty
MAX_TRAIN_RESIDUES = 40_000   # random residue subsample of the train proteins (keeps memory/time bounded)
LAMBDAS = [1e-5, 1e-4, 1e-3]  # L2 penalty grid for the linear probe (chosen on dev)
WINDOW = 7
MAX_LEN = 1022                # ESM-2 positional limit; longer training chains are truncated
N_BOOT = 1000
BASE = "https://huggingface.co/datasets/proteinea/secondary_structure_prediction/resolve/main/"

# %% Setup
import os, sys, time, json, subprocess, hashlib, warnings, gc
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
T0 = time.time()
OUT = "outputs_v2"; os.makedirs(OUT, exist_ok=True)

def log(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(f"{OUT}/run_log.txt", "a") as f: f.write(msg + "\n")

try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    torch = None; DEVICE = "cpu"
log("Device:", DEVICE)
if DEVICE == "cpu":
    log("WARNING: no GPU. Switch to a T4 GPU runtime. Continuing without the 150M model and with one lambda.")
    MODELS = {k: v for k, v in MODELS.items() if "150M" not in k}
    LAMBDAS = [1e-4]

# %% Data
LABELS = {"H": 0, "E": 1, "C": 2}
AA = "ACDEFGHIKLMNPQRSTVWY"; AA_IDX = {a: i for i, a in enumerate(AA)}

def load(name):
    df = pd.read_csv(BASE + name).drop_duplicates(subset="input").reset_index(drop=True)
    prots = []
    for r in df.itertuples():
        seq = r.input[:MAX_LEN]
        y = np.array([LABELS.get(c, -1) for c in r.dssp3[:len(seq)]])
        dis = str(r.disorder).split()
        valid = np.array([float(x) == 1.0 for x in dis[:len(seq)]]) if len(dis) >= len(seq) else np.ones(len(seq), bool)
        prots.append((seq, y, valid & (y >= 0)))
    return prots

TEST = load("CB513.csv")
POOL_ALL = load("training_hhblits.csv")
log(f"CB513 unique proteins: {len(TEST)}, labelled test residues: {sum(p[2].sum() for p in TEST)}")
log(f"Training pool before homology filter: {len(POOL_ALL)}")

# %% Homology filter with MMseqs2 (test proteins vs training pool)
def get_mmseqs():
    if os.path.exists("mmseqs/bin/mmseqs"): return "mmseqs/bin/mmseqs"
    for url in ["https://github.com/soedinglab/MMseqs2/releases/latest/download/mmseqs-linux-avx2.tar.gz",
                "https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz"]:
        if subprocess.call(f"wget -q -O mm.tgz {url} && tar xzf mm.tgz", shell=True) == 0 and os.path.exists("mmseqs/bin/mmseqs"):
            return "mmseqs/bin/mmseqs"
    return None

MM = get_mmseqs()
with open("train.fasta", "w") as f:
    for i, p in enumerate(POOL_ALL): f.write(f">tr{i}\n{p[0]}\n")
with open("test.fasta", "w") as f:
    for i, p in enumerate(TEST): f.write(f">te{i}\n{p[0]}\n")
if MM:
    subprocess.run(f"{MM} easy-search test.fasta train.fasta hits.m8 tmpmm --min-seq-id 0.25 -e 0.001 -s 7.5 > mmseqs.log 2>&1", shell=True, check=True)
    hits = pd.read_csv("hits.m8", sep="\t", header=None) if os.path.getsize("hits.m8") > 0 else pd.DataFrame(columns=range(12))
    bad = set(int(x[2:]) for x in hits[1]) if len(hits) else set()
    test_with_hits = set(int(x[2:]) for x in hits[0]) if len(hits) else set()
    HOMOLOGY = dict(filtered=True, removed_train=len(bad), test_proteins_with_hits=len(test_with_hits),
                    max_identity=float(hits[2].max()) if len(hits) else None)
    hits.to_csv(f"{OUT}/mmseqs_hits.tsv", sep="\t", index=False, header=False)
else:
    bad = set(); HOMOLOGY = dict(filtered=False)
    log("WARNING: MMseqs2 unavailable; training pool NOT homology-filtered.")
POOL_IDX = np.array([i for i in range(len(POOL_ALL)) if i not in bad])
log("Homology filter:", HOMOLOGY, "| training pool after filter:", len(POOL_IDX))

# %% Features
def onehot(seq):
    X = np.zeros((len(seq), 21), np.float32)
    for i, a in enumerate(seq): X[i, AA_IDX.get(a, 20)] = 1
    return X

def window_onehot(seq, w=WINDOW):
    b = onehot(seq); L = len(seq)
    P = np.zeros((L + 2 * w, 21), np.float32); P[w:w + L] = b
    return np.concatenate([P[k:k + L] for k in range(2 * w + 1)], 1)

def trimer_types(seq):
    a = np.array([AA_IDX.get(c, 20) for c in seq]); prev = np.r_[21, a[:-1]]; nxt = np.r_[a[1:], 21]
    return prev * 484 + a * 22 + nxt

def esm_layers(model, tok, prots, layers, masks=None):
    """Stack per-residue hidden states for the chosen layers over all proteins (residues where mask is True)."""
    out = [[] for _ in layers]
    masks = masks if masks is not None else [p[2] for p in prots]
    with torch.no_grad():
        for (seq, y, _), keep in zip(prots, masks):
            if not keep.any(): continue
            enc = tok(seq, return_tensors="pt").to(DEVICE)
            hs = model(**enc, output_hidden_states=True).hidden_states
            for j, l in enumerate(layers):
                out[j].append(hs[l][0, 1:-1][torch.as_tensor(keep, device=DEVICE)].float().cpu().numpy().astype(np.float16))
    return [np.concatenate(o) for o in out]

# %% Probes (GPU if available)
def _t(x): return torch.as_tensor(x, device=DEVICE)

def standardise(Xtr, *others):
    mu = Xtr.mean(0, dtype=np.float64).astype(np.float32); sd = Xtr.std(0, dtype=np.float64).astype(np.float32) + 1e-6
    return [((X.astype(np.float32) - mu) / sd) for X in (Xtr,) + others]

def fit_linear(Xtr, ytr, lam, n_cls=3, iters=150):
    X = _t(Xtr); y = _t(ytr).long()
    W = torch.zeros(X.shape[1], n_cls, device=DEVICE, requires_grad=True)
    b = torch.zeros(n_cls, device=DEVICE, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=iters, line_search_fn="strong_wolfe", history_size=20)
    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(X @ W + b, y) + lam * (W * W).sum()
        loss.backward(); return loss
    opt.step(closure)
    return W.detach(), b.detach()

def predict_linear(model, X):
    W, b = model
    with torch.no_grad(): return (_t(X) @ W + b).argmax(1).cpu().numpy().astype(np.int8)

def probe(Xtr, ytr, Xdev, ydev, Xte, n_cls=3):
    """Standardise on train, choose lambda on dev, return test predictions and chosen lambda."""
    Xtr, Xdev, Xte = standardise(Xtr, Xdev, Xte)
    best = None
    for lam in LAMBDAS:
        m = fit_linear(Xtr, ytr, lam, n_cls)
        acc = (predict_linear(m, Xdev) == ydev).mean() if len(LAMBDAS) > 1 else 0.0
        if best is None or acc > best[0]: best = (acc, lam, m)
    return predict_linear(best[2], Xte), best[1]

def mlp_probe(Xtr, ytr, Xte, hidden=256, steps=400, wd=1e-4, seed=0):
    Xtr, Xte = standardise(Xtr, Xte)
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 3)).to(DEVICE)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=wd)
    X = _t(Xtr); y = _t(ytr).long()
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(0, len(X), (4096,), generator=g).to(DEVICE)
        loss = torch.nn.functional.cross_entropy(net(X[idx]), y[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return net(_t(Xte)).argmax(1).cpu().numpy().astype(np.int8)

def q3(pred, y): return float((pred == y).mean())
def macro_f1(pred, y):
    f = []
    for c in range(3):
        tp = ((pred == c) & (y == c)).sum(); p = (pred == c).sum(); r = (y == c).sum()
        f.append(0.0 if tp == 0 else 2 * tp / (p + r))
    return float(np.mean(f))

# %% Test-set arrays (fixed across seeds)
y_te = np.concatenate([p[1][p[2]] for p in TEST]).astype(np.int8)
prot_te = np.concatenate([np.full(p[2].sum(), i) for i, p in enumerate(TEST)]).astype(np.int16)
pos_te = np.concatenate([np.where(p[2])[0] for p in TEST]).astype(np.int16)
# segment boundary = residue whose label differs from a labelled neighbour in the full chain
bnd = []
for seq, y, keep in TEST:
    b = np.zeros(len(y), bool); b[1:] |= y[1:] != y[:-1]; b[:-1] |= y[:-1] != y[1:]
    bnd.append(b[keep])
boundary_te = np.concatenate(bnd)
tri_te = np.concatenate([trimer_types(p[0])[p[2]] for p in TEST])
aa_te = np.concatenate([np.array([AA_IDX.get(c, 20) for c in p[0]])[p[2]] for p in TEST])
log(f"Test residues: {len(y_te)}  (helix {np.mean(y_te==0):.3f}, strand {np.mean(y_te==1):.3f}, coil {np.mean(y_te==2):.3f})")

# %% Run
from transformers import AutoTokenizer, AutoConfig, EsmModel
rows, PRED, LAMLOG, TIMES = [], {}, [], {}

def record(model, cond, layer, n_layers, seed, pred, lam=None):
    rows.append(dict(model=model, condition=cond, layer=layer, n_layers=n_layers, seed=seed,
                     q3=q3(pred, y_te if cond != "control (3-mer)" else CTRL_TE), macro_f1=macro_f1(pred, y_te), lam=lam))
    if cond in ("pretrained", "random-init", "one-hot", "window one-hot", "majority", "MLP pretrained", "MLP random-init"):
        PRED[f"{model}|{cond}|{layer}|{seed}"] = pred

pre_test_cache = {}
for seed in SEEDS:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(POOL_IDX)
    tr_ids, dev_ids = perm[:N_TRAIN_PROTEINS], perm[N_TRAIN_PROTEINS:N_TRAIN_PROTEINS + N_DEV_PROTEINS]
    TR = [POOL_ALL[i] for i in tr_ids]; DEV = [POOL_ALL[i] for i in dev_ids]
    y_tr_full = np.concatenate([p[1][p[2]] for p in TR])
    sub = np.sort(rng.choice(len(y_tr_full), size=min(MAX_TRAIN_RESIDUES, len(y_tr_full)), replace=False))
    sel = np.zeros(len(y_tr_full), bool); sel[sub] = True
    cuts = np.cumsum([p[2].sum() for p in TR])[:-1]
    TR_MASKS = []
    for p, sp in zip(TR, np.split(sel, cuts)):
        m = np.zeros(len(p[0]), bool); m[np.where(p[2])[0][sp]] = True; TR_MASKS.append(m)
    y_tr = y_tr_full[sub]; y_dev = np.concatenate([p[1][p[2]] for p in DEV])
    tri_tr = np.concatenate([trimer_types(p[0])[p[2]] for p in TR])[sub]
    freq = np.bincount(y_tr, minlength=3) / len(y_tr)
    tri_map = rng.choice(3, size=22 ** 3, p=freq)
    CTRL_TR, CTRL_TE = tri_map[tri_tr].astype(np.int8), tri_map[tri_te].astype(np.int8)
    tri_dev = np.concatenate([trimer_types(p[0])[p[2]] for p in DEV]); CTRL_DEV = tri_map[tri_dev]
    log(f"\n=== seed {seed}: {len(TR)} train proteins ({len(y_tr)} residues used), {len(DEV)} dev proteins ({len(y_dev)} residues)")

    # baselines
    maj = np.full_like(y_te, np.bincount(y_tr).argmax()); record("baseline", "majority", -1, -1, seed, maj)
    for name, fn in [("one-hot", onehot), ("window one-hot", window_onehot)]:
        Xtr = np.concatenate([fn(p[0])[p[2]] for p in TR])[sub]; Xdev = np.concatenate([fn(p[0])[p[2]] for p in DEV])
        Xte = np.concatenate([fn(p[0])[p[2]] for p in TEST])
        pred, lam = probe(Xtr, y_tr, Xdev, y_dev, Xte); record("baseline", name, -1, -1, seed, pred, lam)
    log("  baselines:", {r["condition"]: round(r["q3"], 3) for r in rows if r["seed"] == seed and r["model"] == "baseline"})

    for mname, step in MODELS.items():
        short = mname.split("_")[2]
        tok = AutoTokenizer.from_pretrained(mname)
        cfg = AutoConfig.from_pretrained(mname); n_layers = cfg.num_hidden_layers
        layers = list(range(0, n_layers + 1, step)) + ([n_layers] if n_layers % step else [])
        for cond in ["pretrained", "random-init"]:
            t0 = time.time()
            if cond == "pretrained":
                model = EsmModel.from_pretrained(mname, add_pooling_layer=False)
            else:
                torch.manual_seed(seed); model = EsmModel(cfg, add_pooling_layer=False)
            model = model.to(DEVICE).eval()
            if DEVICE == "cuda": model = model.half()
            Hte = esm_layers(model, tok, TEST, layers)
            Htr = esm_layers(model, tok, TR, layers, TR_MASKS)
            Hdev = esm_layers(model, tok, DEV, layers)
            del model
            if DEVICE == "cuda": torch.cuda.empty_cache()
            for j, l in enumerate(layers):
                pred, lam = probe(Htr[j], y_tr, Hdev[j], y_dev, Hte[j]); record(short, cond, l, n_layers, seed, pred, lam)
                if cond == "pretrained":
                    cp, _ = probe(Htr[j], CTRL_TR, Hdev[j], CTRL_DEV, Hte[j]); record(short, "control (3-mer)", l, n_layers, seed, cp)
            # MLP capacity check at the last layer and at the best linear layer of this seed
            lin = [r for r in rows if r["model"] == short and r["condition"] == cond and r["seed"] == seed]
            best_l = max(lin, key=lambda r: r["q3"])["layer"]
            for l in sorted({best_l, n_layers}):
                j = layers.index(l)
                record(short, f"MLP {cond}", l, n_layers, seed, mlp_probe(Htr[j], y_tr, Hte[j], seed=seed))
            del Htr, Hdev, Hte; gc.collect()
            TIMES[f"{short}|{cond}|{seed}"] = round(time.time() - t0, 1)
            accs = [round(r["q3"], 3) for r in rows if r["model"] == short and r["condition"] == cond and r["seed"] == seed]
            log(f"  {short:>4} {cond:<11} {TIMES[f'{short}|{cond}|{seed}']:6.0f}s  Q3 by layer: {accs}")

res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/results_v2.csv", index=False)
np.savez_compressed(f"{OUT}/predictions_v2.npz", y_test=y_te, protein=prot_te, position=pos_te, boundary=boundary_te,
                    **{k.replace("/", "_"): v for k, v in PRED.items()})
pd.DataFrame({"protein_index": range(len(TEST)), "sequence": [p[0] for p in TEST],
              "labelled_residues": [int(p[2].sum()) for p in TEST]}).to_csv(f"{OUT}/test_proteins.csv", index=False)
log(f"\nExperiment time: {(time.time() - T0) / 60:.1f} min")

# %% Summary, one-SE peaks, bootstrap
g = res.groupby(["model", "condition", "layer"])
summ = g.agg(q3_mean=("q3", "mean"), q3_se=("q3", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
             q3_min=("q3", "min"), q3_max=("q3", "max"), f1_mean=("macro_f1", "mean"), n_layers=("n_layers", "first"),
             lam_mode=("lam", lambda x: x.mode().iloc[0] if x.notna().any() else np.nan)).reset_index()
summ.to_csv(f"{OUT}/summary_v2.csv", index=False)

def peak(short, cond="pretrained"):
    s = summ[(summ.model == short) & (summ.condition == cond)].sort_values("layer")
    best = s.loc[s.q3_mean.idxmax()]
    return int(best.layer), int(s[s.q3_mean >= best.q3_mean - best.q3_se].iloc[0].layer), s

def correct_by_protein(key_fmt):
    """Per-protein correct-residue counts averaged over seeds (for the protein-level bootstrap)."""
    c = np.mean([(PRED[key_fmt.format(s)] == y_te).astype(float) for s in SEEDS], axis=0)
    return np.bincount(prot_te, weights=c, minlength=len(TEST))

n_res = np.bincount(prot_te, minlength=len(TEST)).astype(float)
brng = np.random.default_rng(12345)
BOOT = brng.integers(0, len(TEST), size=(N_BOOT, len(TEST)))
def boot_ci(cnt):
    vals = cnt[BOOT].sum(1) / n_res[BOOT].sum(1)
    return float(cnt.sum() / n_res.sum()), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
def boot_diff(a, b):
    vals = (a[BOOT].sum(1) - b[BOOT].sum(1)) / n_res[BOOT].sum(1)
    return float((a.sum() - b.sum()) / n_res.sum()), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

boot_rows, perclass = [], []
win = correct_by_protein("baseline|window one-hot|-1|{}")
log("\n=== Baselines (Q3 mean over seeds; bootstrap 95% CI) ===")
for cond in ["majority", "one-hot", "window one-hot"]:
    m, lo, hi = boot_ci(correct_by_protein(f"baseline|{cond}|-1|{{}}"))
    boot_rows.append(dict(model="baseline", what=cond, layer=-1, value=m, lo=lo, hi=hi)); log(f"  {cond:<15} {m:.3f} [{lo:.3f}, {hi:.3f}]")

PEAKS = {}
for mname in MODELS:
    short = mname.split("_")[2]
    arg, one_se, s = peak(short); last = int(s.n_layers.iloc[0]); PEAKS[short] = dict(argmax=arg, one_se=one_se, last=last)
    rbest = int(summ[(summ.model == short) & (summ.condition == "random-init")].sort_values("q3_mean").iloc[-1].layer)
    pk = correct_by_protein(f"{short}|pretrained|{one_se}|{{}}"); ls = correct_by_protein(f"{short}|pretrained|{last}|{{}}")
    rb = correct_by_protein(f"{short}|random-init|{rbest}|{{}}")
    out = {"peak Q3": boot_ci(pk), "last-layer Q3": boot_ci(ls), "best random-init Q3": boot_ci(rb),
           "peak - window": boot_diff(pk, win), "peak - best random-init": boot_diff(pk, rb), "peak - last layer": boot_diff(pk, ls)}
    log(f"\n=== ESM-2 {short} ({last} layers) ===  argmax layer {arg}, one-SE peak layer {one_se} (rel. depth {one_se/last:.2f}), best random-init layer {rbest}")
    for k, (m, lo, hi) in out.items():
        boot_rows.append(dict(model=short, what=k, layer=one_se, value=m, lo=lo, hi=hi)); log(f"  {k:<24} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    ctl = summ[(summ.model == short) & (summ.condition == "control (3-mer)") & (summ.layer == one_se)].q3_mean.iloc[0]
    log(f"  selectivity at peak (Q3 - 3-mer control): {s[s.layer == one_se].q3_mean.iloc[0] - ctl:.3f}")
    for c in ["MLP pretrained", "MLP random-init"]:
        mm = summ[(summ.model == short) & (summ.condition == c)]
        for r in mm.itertuples():
            lin = summ[(summ.model == short) & (summ.condition == c.split(' ')[1]) & (summ.layer == r.layer)].q3_mean.iloc[0]
            log(f"  {c:<16} layer {int(r.layer):>2}: MLP {r.q3_mean:.3f} vs linear {lin:.3f}")
    # per-class recall and boundary errors at the peak (seed-averaged)
    for cname, key in [("pretrained peak", f"{short}|pretrained|{one_se}|{{}}"), ("window one-hot", "baseline|window one-hot|-1|{}")]:
        P = [PRED[key.format(sd)] for sd in SEEDS]
        d = dict(model=short, predictor=cname)
        for c, nm in enumerate(["helix", "strand", "coil"]):
            d[f"recall_{nm}"] = float(np.mean([(p[y_te == c] == c).mean() for p in P]))
        d["acc_boundary"] = float(np.mean([(p[boundary_te] == y_te[boundary_te]).mean() for p in P]))
        d["acc_interior"] = float(np.mean([(p[~boundary_te] == y_te[~boundary_te]).mean() for p in P]))
        cm = np.zeros((3, 3))
        for p in P: cm += np.bincount(y_te * 3 + p, minlength=9).reshape(3, 3)
        d["confusion_rows_true_HEC"] = (cm / cm.sum(1, keepdims=True)).round(3).tolist()
        perclass.append(d)
        log(f"  {cname:<16} recall H/E/C {d['recall_helix']:.3f}/{d['recall_strand']:.3f}/{d['recall_coil']:.3f}  "
            f"boundary {d['acc_boundary']:.3f} vs interior {d['acc_interior']:.3f}")

pd.DataFrame(boot_rows).to_csv(f"{OUT}/bootstrap_v2.csv", index=False)
pd.DataFrame(perclass).to_csv(f"{OUT}/per_class_v2.csv", index=False)
env = dict(device=DEVICE, gpu=torch.cuda.get_device_name(0) if DEVICE == "cuda" else None, python=sys.version.split()[0],
           torch=torch.__version__, numpy=np.__version__, pandas=pd.__version__,
           transformers=__import__("transformers").__version__, homology=HOMOLOGY, peaks=PEAKS, times_s=TIMES,
           settings=dict(SEEDS=SEEDS, N_TRAIN_PROTEINS=N_TRAIN_PROTEINS, N_DEV_PROTEINS=N_DEV_PROTEINS,
                         MAX_TRAIN_RESIDUES=MAX_TRAIN_RESIDUES, LAMBDAS=LAMBDAS, WINDOW=WINDOW, MODELS=MODELS),
           total_minutes=round((time.time() - T0) / 60, 1))
json.dump(env, open(f"{OUT}/environment_v2.json", "w"), indent=1)
log("\nEnvironment:", json.dumps(env))

# %% Figures
import matplotlib; import matplotlib.pyplot as plt
names = [m.split("_")[2] for m in MODELS]
base = summ[summ.model == "baseline"].set_index("condition")
fig, axes = plt.subplots(1, len(names), figsize=(5.6 * len(names), 4.6), sharey=True); axes = np.atleast_1d(axes)
for ax, short in zip(axes, names):
    for cond, col, ls in [("pretrained", "#1f5fa8", "-"), ("random-init", "#e07b1a", "-"), ("control (3-mer)", "#8a8a8a", "--")]:
        s = summ[(summ.model == short) & (summ.condition == cond)].sort_values("layer")
        ax.errorbar(s.layer, s.q3_mean, yerr=s.q3_se, marker="o", ms=3.5, capsize=2.5, color=col, ls=ls, label=cond)
    for cond, ls, col in [("one-hot", ":", "#333333"), ("window one-hot", "-.", "#333333"), ("majority", "-", "#bbbbbb")]:
        ax.axhline(base.loc[cond, "q3_mean"], color=col, ls=ls, lw=1.2, label=cond)
    pk = PEAKS[short]["one_se"]; ax.axvline(pk, color="#1f5fa8", alpha=0.2, lw=8, label="peak (one-SE rule)")
    ax.set_title(f"ESM-2 {short} (peak = layer {pk} of {PEAKS[short]['last']})"); ax.set_xlabel("Layer (0 = embedding)"); ax.grid(alpha=0.3)
axes[0].set_ylabel("Q3 on CB513 (mean ± SE, 3 seeds)")
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=7, fontsize=8.5, frameon=False)
plt.tight_layout(rect=(0, 0.07, 1, 1)); plt.savefig(f"{OUT}/fig_layers_v2.png", dpi=200); plt.show()

plt.figure(figsize=(6.2, 4.6))
for short, c in zip(names, ["#1f5fa8", "#2a9d8f", "#6a3d9a"]):
    s = summ[(summ.model == short) & (summ.condition == "pretrained")].sort_values("layer")
    plt.errorbar(s.layer / s.n_layers, s.q3_mean, yerr=s.q3_se, marker="o", ms=3.5, capsize=2.5, color=c, label=f"{short} pretrained")
    r = summ[(summ.model == short) & (summ.condition == "random-init")].sort_values("layer")
    plt.plot(r.layer / r.n_layers, r.q3_mean, ls="--", color=c, alpha=0.6, label=f"{short} random-init")
plt.axhline(base.loc["window one-hot", "q3_mean"], color="#333333", ls="-.", lw=1.2, label="window one-hot")
plt.xlabel("Relative depth (layer ÷ number of layers)"); plt.ylabel("Q3 on CB513 (mean ± SE)"); plt.grid(alpha=0.3)
plt.legend(fontsize=7.5); plt.tight_layout(); plt.savefig(f"{OUT}/fig_relative_depth_v2.png", dpi=200); plt.show()

# %% Package and download
import shutil
shutil.make_archive("outputs_v2", "zip", OUT)
log(f"Saved outputs_v2.zip. Total time {(time.time() - T0) / 60:.1f} min")
try:
    from google.colab import files; files.download("outputs_v2.zip")
except ImportError:
    pass
