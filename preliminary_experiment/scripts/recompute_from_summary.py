"""Recompute every headline number in the report from results/summary.csv.

No GPU, no ESM-2 download, no internet: runs in a second on a laptop.
    python scripts/recompute_from_summary.py            # prints the tables
    python scripts/recompute_from_summary.py --check    # also asserts the values quoted in the report

summary.csv columns: model, condition, layer, acc_mean, acc_se, acc_min, acc_max, f1_mean, n_layers
(acc = Q3 accuracy on held-out test proteins; mean/SE/min/max over 3 seeds; SE = SD/sqrt(3)).
"""
import sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
s = pd.read_csv(HERE / "results" / "summary.csv")


def peak(model, cond="pretrained"):
    """One-standard-error rule: shallowest layer whose mean is >= best mean - SE(best)."""
    d = s[(s.model == model) & (s.condition == cond)].sort_values("layer")
    best = d.loc[d.acc_mean.idxmax()]
    one_se = d[d.acc_mean >= best.acc_mean - best.acc_se].iloc[0]
    return d, best, one_se


def row(model, cond, layer=None):
    d = s[(s.model == model) & (s.condition == cond)]
    if layer is not None:
        d = d[d.layer == layer]
    return d.iloc[0]


base = {c: row("baseline", c) for c in ["majority", "one-hot", "window one-hot (±7)"]}
print("Table 1 — main comparison (Q3 mean ± SE [min, max], macro-F1)")
for name, r in base.items():
    print(f"  {name:28s} {r.acc_mean:.3f} ± {r.acc_se:.3f} [{r.acc_min:.3f}, {r.acc_max:.3f}]  F1 {r.f1_mean:.3f}")

out = {}
for m in ["8M", "35M"]:
    d, best, pk = peak(m)
    rnd = s[(s.model == m) & (s.condition == "random-init")]
    rbest = rnd.loc[rnd.acc_mean.idxmax()]
    ctl = row(m, "control task (3-mer)", pk.layer)
    out[m] = dict(argmax=int(best.layer), peak=int(pk.layer), q3=pk.acc_mean, se=pk.acc_se,
                  lo=pk.acc_min, hi=pk.acc_max, f1=pk.f1_mean, rand=rbest.acc_mean, rand_layer=int(rbest.layer),
                  ctl3=ctl.acc_mean, sel=pk.acc_mean - ctl.acc_mean,
                  gain_window=pk.acc_mean - base["window one-hot (±7)"].acc_mean,
                  gain_rand=pk.acc_mean - rbest.acc_mean, n_layers=int(pk.n_layers),
                  ctl_aa_min=s[(s.model == m) & (s.condition == "control task (amino acid)")].acc_mean.min())
    o = out[m]
    print(f"  Random-init ESM-2 {m:4s} best layer {o['rand_layer']}: {o['rand']:.3f}")
    print(f"  Pretrained ESM-2 {m:4s} peak layer {o['peak']} of {o['n_layers']} (argmax {o['argmax']}): "
          f"{o['q3']:.3f} ± {o['se']:.3f} [{o['lo']:.3f}, {o['hi']:.3f}]  F1 {o['f1']:.3f}")
    print(f"      3-mer control at peak {o['ctl3']:.3f} -> selectivity {o['sel']:.3f}; "
          f"gain over window {100*o['gain_window']:.1f} pts; over best random-init {100*o['gain_rand']:.1f} pts; "
          f"min per-amino-acid control {o['ctl_aa_min']:.3f}")

if "--check" in sys.argv:
    def close(a, b, tol=0.0006):
        assert abs(a - b) <= tol, (a, b)
    close(base["majority"].acc_mean, 0.440); close(base["one-hot"].acc_mean, 0.488)
    close(base["window one-hot (±7)"].acc_mean, 0.618)
    assert out["8M"]["peak"] == 5 and out["8M"]["argmax"] == 6
    assert out["35M"]["peak"] == 11 and out["35M"]["argmax"] == 11
    close(out["8M"]["q3"], 0.732); close(out["35M"]["q3"], 0.780)
    close(out["8M"]["rand"], 0.514); close(out["35M"]["rand"], 0.507)
    close(out["8M"]["sel"], 0.312); close(out["35M"]["sel"], 0.364)
    close(out["8M"]["gain_window"], 0.114, 0.001); close(out["35M"]["gain_window"], 0.162, 0.001)
    close(out["8M"]["gain_rand"], 0.218, 0.001); close(out["35M"]["gain_rand"], 0.273, 0.001)
    assert min(out["8M"]["ctl_aa_min"], out["35M"]["ctl_aa_min"]) >= 0.97
    tri = s[s.condition == "control task (3-mer)"].acc_mean
    assert 0.405 <= tri.min() and tri.max() <= 0.428
    print("\nAll values quoted in the report match summary.csv.")
