# Exported verbatim from ESM2_layer_probing.ipynb (the notebook that produced the reported results).

# %% [markdown]
# # Where does ESM-2 encode secondary structure? Layer-wise probing pilot
# 
# **How to run (Google Colab):** Runtime → Change runtime type → **T4 GPU** (CPU also works, just slower) → Runtime → **Run all**.
# 
# What this notebook does, for each ESM-2 model listed in `MODELS`:
# 1. Samples 200 unique CB513 proteins, splits them 160 train / 40 test **by protein**.
# 2. Extracts every residue's hidden vector at **every layer** (frozen model).
# 3. Trains a **linear probe** (logistic regression) per layer to predict 3-state secondary structure (H/E/C).
# 4. Repeats with the **same architecture with random weights** (random-initialization control).
# 5. Runs the **control task** (Hewitt & Liang 2019) two ways: a random fixed label per amino-acid type (only 20 types),
#    and per 3-residue neighbourhood (~9,000 types, closer to a word vocabulary) → selectivity = real − control accuracy.
# 6. Baselines: majority class, one-hot amino acid, windowed one-hot (±7 neighbours).
# 7. Repeats everything for 3 seeds; reports mean ± standard error, and the **peak layer by the one-standard-error rule**.
# 
# Outputs: `results.csv`, `summary.csv`, `fig_layers.png`, `fig_relative_depth.png`.

# %%
# Settings — edit here
MODELS = [
    "facebook/esm2_t6_8M_UR50D",     # 6 layers, width 320
    "facebook/esm2_t12_35M_UR50D",   # 12 layers, width 480
    # "facebook/esm2_t30_150M_UR50D",  # 30 layers, width 640 — uncomment on a GPU runtime (~10-15 extra min)
]
SEEDS = [0, 1, 2]
N_PROTEINS = 200      # proteins sampled per seed
N_TRAIN = 160         # the rest (40) are test proteins
WINDOW = 7            # windowed one-hot uses residues i-7 .. i+7
PROBE_C = 1.0         # inverse regularization strength of the logistic-regression probe (fixed, not tuned)
DATA_URL = "https://huggingface.co/datasets/proteinea/secondary_structure_prediction/resolve/main/CB513.csv"

# %%
# Imports and data
import time, numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoConfig, EsmModel
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
import warnings; warnings.filterwarnings("ignore")

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

df = pd.read_csv(DATA_URL)
df = df.drop_duplicates(subset="input").reset_index(drop=True)
print(f"CB513 rows after removing duplicate sequences: {len(df)}")

LABELS = {"H": 0, "E": 1, "C": 2}
AA = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AA)}          # anything else -> index 20 ("other")

def protein_arrays(row):
    """Per-residue labels and a validity mask (drops residues marked disordered in the dataset)."""
    seq, ss = row.input, row.dssp3
    valid = np.array([float(x) == 1.0 for x in row.disorder.split()])
    y = np.array([LABELS.get(c, -1) for c in ss])
    keep = valid & (y >= 0)
    return seq, y, keep

PROTEINS = [protein_arrays(r) for r in df.itertuples()]

# %%
# Feature builders
def onehot(seq):
    X = np.zeros((len(seq), 21), dtype=np.float32)
    for i, a in enumerate(seq):
        X[i, AA_IDX.get(a, 20)] = 1
    return X

def window_onehot(seq, w=WINDOW):
    base = onehot(seq)
    L = len(seq)
    padded = np.zeros((L + 2 * w, 21), dtype=np.float32); padded[w:w + L] = base
    return np.concatenate([padded[k:k + L] for k in range(2 * w + 1)], axis=1)

@torch.no_grad()
def esm_all_layers(model, tok, seq):
    """Returns array (n_layers+1, L, d): layer 0 = embeddings, layer k = after block k. Drops <cls>/<eos>."""
    enc = tok(seq, return_tensors="pt").to(device)
    out = model(**enc, output_hidden_states=True)
    hs = torch.stack(out.hidden_states)[:, 0, 1:-1, :]   # (layers+1, L, d)
    return hs.float().cpu().numpy().astype(np.float16)

# %%
# Probe
def fit_probe(Xtr, ytr, Xte, yte):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=PROBE_C, max_iter=300)
    clf.fit(sc.transform(Xtr), ytr)
    p = clf.predict(sc.transform(Xte))
    return accuracy_score(yte, p), f1_score(yte, p, average="macro")

# %%
# Run everything
rows = []
t_start = time.time()
for seed in SEEDS:
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(PROTEINS), size=N_PROTEINS, replace=False)
    tr_ids, te_ids = chosen[:N_TRAIN], chosen[N_TRAIN:]
    ytr = np.concatenate([PROTEINS[i][1][PROTEINS[i][2]] for i in tr_ids])
    yte = np.concatenate([PROTEINS[i][1][PROTEINS[i][2]] for i in te_ids])

    # Control-task labels: each amino-acid type -> a random label drawn from the training label distribution
    label_freq = np.bincount(ytr, minlength=3) / len(ytr)
    aa_map = rng.choice(3, size=21, p=label_freq)              # 21 types (20 amino acids + other)
    tri_map = rng.choice(3, size=22 ** 3, p=label_freq)        # 3-mer types (previous, current, next residue; 21 = chain end)
    def types(seq):
        a = np.array([AA_IDX.get(c, 20) for c in seq]); prev = np.r_[21, a[:-1]]; nxt = np.r_[a[1:], 21]
        return a, prev * 22 * 22 + a * 22 + nxt
    def ctrl_labels(ids, which):
        out = []
        for i in ids:
            a, tri = types(PROTEINS[i][0])
            out.append((aa_map[a] if which == "aa" else tri_map[tri])[PROTEINS[i][2]])
        return np.concatenate(out)
    CONTROLS = {"control task (amino acid)": (ctrl_labels(tr_ids, "aa"), ctrl_labels(te_ids, "aa")),
                "control task (3-mer)": (ctrl_labels(tr_ids, "tri"), ctrl_labels(te_ids, "tri"))}

    # Majority class
    maj = np.bincount(ytr).argmax()
    rows.append(dict(model="baseline", condition="majority", layer=np.nan, n_layers=np.nan, seed=seed,
                     acc=accuracy_score(yte, np.full_like(yte, maj)), macro_f1=f1_score(yte, np.full_like(yte, maj), average="macro")))
    # One-hot and windowed one-hot
    for name, fn in [("one-hot", onehot), (f"window one-hot (±{WINDOW})", window_onehot)]:
        Xtr = np.concatenate([fn(PROTEINS[i][0])[PROTEINS[i][2]] for i in tr_ids])
        Xte = np.concatenate([fn(PROTEINS[i][0])[PROTEINS[i][2]] for i in te_ids])
        acc, f1 = fit_probe(Xtr, ytr, Xte, yte)
        rows.append(dict(model="baseline", condition=name, layer=np.nan, n_layers=np.nan, seed=seed, acc=acc, macro_f1=f1))

    for mname in MODELS:
        tok = AutoTokenizer.from_pretrained(mname)
        pretrained = EsmModel.from_pretrained(mname, add_pooling_layer=False).to(device).eval()
        torch.manual_seed(seed)   # same architecture, freshly random weights (different per seed)
        random_init = EsmModel(AutoConfig.from_pretrained(mname), add_pooling_layer=False).to(device).eval()
        n_layers = pretrained.config.num_hidden_layers
        short = mname.split("_")[2]   # "8M", "35M", "150M"

        for cond, model in [("pretrained", pretrained), ("random-init", random_init)]:
            t0 = time.time()
            H = {i: esm_all_layers(model, tok, PROTEINS[i][0]) for i in chosen}
            for layer in range(n_layers + 1):
                Xtr = np.concatenate([H[i][layer][PROTEINS[i][2]] for i in tr_ids]).astype(np.float32)
                Xte = np.concatenate([H[i][layer][PROTEINS[i][2]] for i in te_ids]).astype(np.float32)
                acc, f1 = fit_probe(Xtr, ytr, Xte, yte)
                rows.append(dict(model=short, condition=cond, layer=layer, n_layers=n_layers, seed=seed, acc=acc, macro_f1=f1))
                if cond == "pretrained":   # control tasks on the pretrained representations -> selectivity
                    for cname, (c_tr, c_te) in CONTROLS.items():
                        cacc, cf1 = fit_probe(Xtr, c_tr, Xte, c_te)
                        rows.append(dict(model=short, condition=cname, layer=layer, n_layers=n_layers, seed=seed, acc=cacc, macro_f1=cf1))
            del H
            print(f"seed {seed} | {short:>4} | {cond:<11} done in {time.time()-t0:5.0f}s")
        del pretrained, random_init
        if device == "cuda": torch.cuda.empty_cache()

res = pd.DataFrame(rows)
res["rel_depth"] = res.layer / res.n_layers
res.to_csv("results.csv", index=False)
print(f"\nTotal time: {(time.time()-t_start)/60:.1f} min")

# %%
# Summary: mean ± standard error over seeds, and the one-standard-error peak rule
g = res.groupby(["model", "condition", "layer"], dropna=False)
summ = g.agg(acc_mean=("acc", "mean"), acc_se=("acc", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
             acc_min=("acc", "min"), acc_max=("acc", "max"), f1_mean=("macro_f1", "mean"),
             n_layers=("n_layers", "first")).reset_index()
summ.to_csv("summary.csv", index=False)

def peaks(model, cond="pretrained"):
    s = summ[(summ.model == model) & (summ.condition == cond)].sort_values("layer")
    best = s.loc[s.acc_mean.idxmax()]
    threshold = best.acc_mean - best.acc_se
    one_se = s[s.acc_mean >= threshold].iloc[0]          # shallowest layer within 1 SE of the best
    return int(best.layer), int(one_se.layer), best, s

print("=== Baselines (Q3 accuracy, mean over seeds [min–max]) ===")
for _, r in summ[summ.model == "baseline"].iterrows():
    print(f"  {r.condition:<22} {r.acc_mean:.3f} [{r.acc_min:.3f}–{r.acc_max:.3f}]")

for short in [m.split("_")[2] for m in MODELS]:
    arg, one_se, best, s = peaks(short)
    rnd = summ[(summ.model == short) & (summ.condition == "random-init")]
    ctl_aa = summ[(summ.model == short) & (summ.condition == "control task (amino acid)")].set_index("layer")
    ctl_tri = summ[(summ.model == short) & (summ.condition == "control task (3-mer)")].set_index("layer")
    print(f"\n=== ESM-2 {short} ({int(best.n_layers)} layers) ===")
    print(f"  Pretrained best layer by argmax: {arg}  (Q3 {best.acc_mean:.3f} ± {best.acc_se:.3f} SE)")
    print(f"  Peak layer by one-SE rule:       {one_se}  (relative depth {one_se/best.n_layers:.2f})")
    print(f"  Random-init best:                {rnd.acc_mean.max():.3f} at layer {int(rnd.loc[rnd.acc_mean.idxmax(), 'layer'])}")
    print("  layer | pretrained    | random-init | control (aa) | control (3-mer) | selectivity (3-mer)")
    for _, r in s.iterrows():
        rr = rnd[rnd.layer == r.layer].acc_mean.iloc[0]
        ca, ct = ctl_aa.loc[r.layer, "acc_mean"], ctl_tri.loc[r.layer, "acc_mean"]
        print(f"  {int(r.layer):>5} | {r.acc_mean:.3f}±{r.acc_se:.3f} | {rr:.3f}       | {ca:.3f}        | {ct:.3f}           | {r.acc_mean-ct:+.3f}")

# %%
# Figures
import matplotlib.pyplot as plt
model_names = [m.split("_")[2] for m in MODELS]
base = summ[summ.model == "baseline"].set_index("condition")
colors = {"pretrained": "#1f5fa8", "random-init": "#e07b1a", "control task (3-mer)": "#8a8a8a"}

fig, axes = plt.subplots(1, len(model_names), figsize=(6.5 * len(model_names), 5.4), sharey=True)
axes = np.atleast_1d(axes)
for ax, short in zip(axes, model_names):
    for cond in ["pretrained", "random-init", "control task (3-mer)"]:
        s = summ[(summ.model == short) & (summ.condition == cond)].sort_values("layer")
        ax.errorbar(s.layer, s.acc_mean, yerr=s.acc_se, marker="o", ms=4, capsize=3, color=colors[cond],
                    label=cond, ls="--" if cond.startswith("control") else "-")
    for cond, ls, c in [("one-hot", ":", "#333333"), (f"window one-hot (±{WINDOW})", "-.", "#333333"), ("majority", "-", "#bbbbbb")]:
        ax.axhline(base.loc[cond, "acc_mean"], color=c, ls=ls, lw=1.3, label=cond)
    _, one_se, best, _ = peaks(short)
    ax.axvline(one_se, color=colors["pretrained"], alpha=0.2, lw=8, label="peak layer (one-SE rule)")
    ax.set_title(f"ESM-2 {short}: linear-probe Q3 by layer (peak = layer {one_se})")
    ax.set_xlabel("Layer (0 = embedding)"); ax.grid(alpha=0.3)
axes[0].set_ylabel("Q3 accuracy on test proteins (mean ± SE, 3 seeds)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, frameon=False)
plt.tight_layout(rect=(0, 0.1, 1, 1)); plt.savefig("fig_layers.png", dpi=200); plt.show()

plt.figure(figsize=(6.5, 4.8))
for short, c in zip(model_names, ["#1f5fa8", "#2a9d8f", "#6a3d9a"]):
    s = summ[(summ.model == short) & (summ.condition == "pretrained")].sort_values("layer")
    plt.errorbar(s.layer / s.n_layers, s.acc_mean, yerr=s.acc_se, marker="o", ms=4, capsize=3, color=c, label=f"ESM-2 {short} pretrained")
    r = summ[(summ.model == short) & (summ.condition == "random-init")].sort_values("layer")
    plt.plot(r.layer / r.n_layers, r.acc_mean, ls="--", color=c, alpha=0.6, label=f"ESM-2 {short} random-init")
plt.axhline(base.loc["one-hot", "acc_mean"], color="#333333", ls=":", lw=1.2, label="one-hot")
plt.xlabel("Relative depth (layer ÷ number of layers)"); plt.ylabel("Q3 accuracy (mean ± SE, 3 seeds)")
plt.title("Pretrained vs random-init across model sizes"); plt.grid(alpha=0.3); plt.legend(fontsize=8)
plt.tight_layout(); plt.savefig("fig_relative_depth.png", dpi=200); plt.show()

# %%
# Download outputs (Colab only)
try:
    from google.colab import files
    for f in ["results.csv", "summary.csv", "fig_layers.png", "fig_relative_depth.png"]:
        files.download(f)
except ImportError:
    print("Not on Colab — outputs saved in the current folder.")
