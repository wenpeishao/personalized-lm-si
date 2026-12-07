# -*- coding: utf-8 -*-
# Representation-readout CONTROL BATTERY (CPU, existing npz).
# Addresses the concern that the representation arm never went through the
# controls the expression arm passed:
#   (1) discriminant specificity: decode each EMA construct + nuisances at best layer
#   (2) confound partials: does SI decode survive controlling msg count / screen volume / valence?
#   (3) placebo / shuffle floor
#   (4) bootstrap + Fisher-z 95% CI on the headline decode
# For all 4 model families with existing activation npz.
import os, csv, json, numpy as np
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut

SB = "<RESULTS_DIR>"
AR = "<RESULTS_DIR>"
CSV = "<RESULTS_DIR>/participant_summary.csv"
OUT = "<RESULTS_DIR>/repr_control_battery.json"

FAMILIES = {
    "qwen3":      "agent_acts_layers_qwen3.npz",
    "llama":      "agent_acts_layers_llama.npz",
    "qwen25base": "agent_acts_layers_qwen25base.npz",
    "qwen25inst": "agent_acts_layers_qwen25inst.npz",
}
# EMA outcomes: headline + discriminant constructs
OUTCOMES = ["si_mean", "si_max", "burden_mean", "belong_mean", "na_mean", "pa_mean"]
# nuisance / confound columns (also decoded, and partialled out of si decode)
CONFOUNDS = ["n_messages", "screenshots_per_day", "msg_valence_mean"]

def load_csv():
    rows = {}
    for r in csv.DictReader(open(CSV)):
        rows[r["ID"]] = r
    return rows

def col(rows, pids_keep, name):
    out = []
    for pid in pids_keep:
        v = rows[pid].get(name, "")
        out.append(float(v) if v not in ("", "NA", None) else np.nan)
    return np.array(out)

def loo_pred(X, y, nc=20):
    pred = np.zeros(len(y))
    for tr, te in LeaveOneOut().split(X):
        sc = StandardScaler().fit(X[tr])
        pca = PCA(n_components=min(nc, len(tr) - 1)).fit(sc.transform(X[tr]))
        Ztr = pca.transform(sc.transform(X[tr])); Zte = pca.transform(sc.transform(X[te]))
        m = RidgeCV(alphas=[1, 10, 100, 1000, 10000]).fit(Ztr, y[tr]); pred[te] = m.predict(Zte)
    return pred

def partial_r(x, y, covars):
    # partial correlation of x,y controlling covars (columns). residualize both, correlate.
    C = np.column_stack([np.ones(len(x))] + [c for c in covars])
    bx = np.linalg.lstsq(C, x, rcond=None)[0]; rx = x - C @ bx
    by = np.linalg.lstsq(C, y, rcond=None)[0]; ry = y - C @ by
    r, p = stats.pearsonr(rx, ry)
    return r, p

def fisher_ci(r, n, alpha=0.05):
    if abs(r) >= 1: return (r, r)
    z = np.arctanh(r); se = 1.0 / np.sqrt(n - 3); zc = stats.norm.ppf(1 - alpha / 2)
    return (np.tanh(z - zc * se), np.tanh(z + zc * se))

def main():
    rows = load_csv()
    results = {}
    for fam, fn in FAMILIES.items():
        p = os.path.join(SB, fn)
        if not os.path.exists(p): p = os.path.join(AR, fn)
        if not os.path.exists(p):
            print(f"MISSING {fam}: {fn}"); continue
        d = np.load(p, allow_pickle=True)
        pids = [x if isinstance(x, str) else x.decode() for x in d["pids"]]
        acts = d["acts"]  # [n, layers, hidden]
        keep_idx = [i for i, pid in enumerate(pids) if pid in rows and rows[pid].get("si_mean", "") not in ("", "NA")]
        pids_keep = [pids[i] for i in keep_idx]
        acts = acts[keep_idx]
        y_si = col(rows, pids_keep, "si_mean")
        n, nL, H = acts.shape
        print(f"\n=== {fam}: n={n} layers={nL} hidden={H} ===")

        # find best layer for si_mean
        rs = []
        for L in range(nL):
            pr = loo_pred(acts[:, L, :], y_si)
            rs.append(stats.pearsonr(pr, y_si)[0])
        best = int(np.argmax(rs)); r_best = rs[best]
        pred_best = loo_pred(acts[:, best, :], y_si)
        ci = fisher_ci(r_best, n)
        # bootstrap CI on paired (pred, y)
        rng = np.random.RandomState(0); boots = []
        for _ in range(2000):
            idx = rng.randint(0, n, n)
            if np.std(y_si[idx]) < 1e-9: continue
            boots.append(stats.pearsonr(pred_best[idx], y_si[idx])[0])
        boot_lo, boot_hi = np.percentile(boots, [2.5, 97.5])
        print(f"  best layer={best}  si LOOCV r={r_best:+.3f}  Fisher95=[{ci[0]:+.3f},{ci[1]:+.3f}]  boot95=[{boot_lo:+.3f},{boot_hi:+.3f}]")

        # (1) discriminant specificity: decode each outcome at the best layer
        disc = {}
        for oc in OUTCOMES + CONFOUNDS:
            yv = col(rows, pids_keep, oc)
            m = ~np.isnan(yv)
            if m.sum() < 10 or np.std(yv[m]) < 1e-9:
                disc[oc] = None; continue
            pr = loo_pred(acts[m][:, best, :], yv[m])
            rr = stats.pearsonr(pr, yv[m])[0]
            disc[oc] = round(float(rr), 3)
        print(f"  discriminant @L{best}: " + "  ".join(f"{k}={v}" for k, v in disc.items()))

        # (2) confound partials: si decode surviving control of msg count / screen vol / valence
        cvs = []
        for cf in CONFOUNDS:
            cv = col(rows, pids_keep, cf)
            # mean-impute nans
            if np.isnan(cv).any(): cv = np.where(np.isnan(cv), np.nanmean(cv), cv)
            cvs.append(cv)
        pr_si, pp_si = partial_r(pred_best, y_si, cvs)
        # also each confound alone
        singles = {}
        for cf, cv in zip(CONFOUNDS, cvs):
            singles[cf] = round(float(partial_r(pred_best, y_si, [cv])[0]), 3)
        print(f"  si decode r={r_best:+.3f} -> partial (all confounds) r={pr_si:+.3f} p={pp_si:.3f}; single-control: {singles}")

        # (3) placebo / shuffle floor
        rng2 = np.random.RandomState(7); shuf = []
        for _ in range(200):
            yp = rng2.permutation(y_si); shuf.append(stats.pearsonr(loo_pred(acts[:, best, :], yp), yp)[0])
        shuf = np.array(shuf)
        print(f"  shuffle floor: mean r={shuf.mean():+.3f}  95pct upper={np.percentile(shuf,95):+.3f}  (headline {r_best:+.3f})")

        results[fam] = {
            "n": n, "best_layer": best, "si_r": round(float(r_best), 3),
            "si_fisher95": [round(float(ci[0]), 3), round(float(ci[1]), 3)],
            "si_boot95": [round(float(boot_lo), 3), round(float(boot_hi), 3)],
            "discriminant": disc,
            "si_partial_all_confounds_r": round(float(pr_si), 3),
            "si_partial_all_confounds_p": round(float(pp_si), 4),
            "si_partial_single": singles,
            "shuffle_floor_mean": round(float(shuf.mean()), 3),
            "shuffle_floor_p95": round(float(np.percentile(shuf, 95)), 3),
        }
    json.dump(results, open(OUT, "w"), indent=2)
    print(f"\nsaved -> {OUT}")

main()
