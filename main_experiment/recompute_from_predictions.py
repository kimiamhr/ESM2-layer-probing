"""Recompute the main-experiment metrics from saved per-residue predictions (no GPU, no ESM-2).
    python recompute_from_predictions.py outputs_v2/predictions_v2.npz
Prints Q3 per model/condition/layer (mean over seeds), the one-SE peak, and paired protein-level
bootstrap intervals for peak - windowed one-hot, as in Table 1 of the report."""
import sys, re, numpy as np
from collections import defaultdict
d = np.load(sys.argv[1] if len(sys.argv) > 1 else "outputs_v2/predictions_v2.npz")
y, prot = d["y_test"], d["protein"]
acc = defaultdict(dict)                       # (model, cond, layer) -> {seed: q3}
for k in d.files:
    if "|" not in k: continue
    m, c, l, s = k.split("|"); acc[(m, c, int(l))][int(s)] = float((d[k] == y).mean())
def mean_se(v): v = np.array(list(v.values())); return v.mean(), v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
for key in sorted(acc): print("%-8s %-16s %3d  Q3 %.3f ± %.3f" % (*key, *mean_se(acc[key])))
n_prot = prot.max() + 1; n_res = np.bincount(prot, minlength=n_prot).astype(float)
def per_protein(m, c, l):
    seeds = sorted(acc[(m, c, l)]); return np.mean([np.bincount(prot, weights=(d[f"{m}|{c}|{l}|{s}"] == y), minlength=n_prot) for s in seeds], 0)
B = np.random.default_rng(12345).integers(0, n_prot, size=(1000, n_prot))
win = per_protein("baseline", "window one-hot", -1)
for m in sorted({k[0] for k in acc if k[0] != "baseline"}, key=lambda x: float(re.sub("M", "", x))):
    layers = sorted(l for (mm, c, l) in acc if mm == m and c == "pretrained")
    stats = {l: mean_se(acc[(m, "pretrained", l)]) for l in layers}
    best = max(layers, key=lambda l: stats[l][0]); thr = stats[best][0] - stats[best][1]
    peak = min(l for l in layers if stats[l][0] >= thr)
    pk = per_protein(m, "pretrained", peak)
    diff = (pk[B].sum(1) - win[B].sum(1)) / n_res[B].sum(1)
    print(f"{m}: peak layer {peak} (argmax {best}); Q3 {pk.sum()/n_res.sum():.3f}; "
          f"peak - window {100*(pk.sum()-win.sum())/n_res.sum():+.1f} [{100*np.percentile(diff,2.5):+.1f}, {100*np.percentile(diff,97.5):+.1f}] points")
