"""
exp20 Step 3 validation (V9-V11). Writes data/validation_step3.json.

V9 : Exact invariants. Both shuffles keep N and the per-layer counts n(y);
     CSH keeps the multiset of column occupancy patterns; LSH does not.
V10: Replay. Regenerating Step 2 films from their Step 2 seeds through the
     Step 3 pipeline gives grown-film rows identical to step2_raw_results.csv,
     so G in Step 3 is the same ensemble as Step 2.
V11: Null test. A RAND 3 film is already uncorrelated, so shuffling it must
     not change P or S' beyond noise (CSH: same ensemble exactly; LSH: same
     up to fixing n(y), an O(1/N) effect). Pass: |z| < 3 for every pair.
"""

import json
import os

import numpy as np
import pandas as pd

from cluster_stats import film_stats
from growth_rules_3d import deposit
from run_step2 import FIELDS2
from run_step3 import run_unit, variants_of

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
out = {}

# V9 ---------------------------------------------------------------------------
v9 = {}
rng = np.random.default_rng(7)
for lab, r, p in [("BD", "BD", None), ("BDSTICK 0.2", "BDSTICK", 0.2), ("MIX 0.5", "MIX", 0.5)]:
    for th in (0.8, 1.6, 3.0):
        ss = np.random.SeedSequence(int(rng.integers(1 << 30)))
        occ, h, n = deposit(64, th, r, p, np.random.default_rng(ss))
        cols = lambda o: sorted(map(bytes, o.reshape(o.shape[0], -1).T))
        res = {}
        for var, o, hh in variants_of(occ, h, ss):
            res[var] = dict(N_ok=int(o.sum()) == n,
                            ny_ok=bool(np.array_equal(o.sum(axis=(1, 2)), occ.sum(axis=(1, 2)))),
                            columns_same=cols(o) == cols(occ),
                            h_ok=bool(np.array_equal(hh, h)) if var == "G" else None)
        ok = (all(v["N_ok"] and v["ny_ok"] for v in res.values()) and res["G"]["h_ok"]
              and res["CSH"]["columns_same"] and not res["LSH"]["columns_same"])
        v9[f"{lab} theta={th}"] = dict(res, PASS=bool(ok))
out["V9"] = dict(cases=v9, PASS=all(c["PASS"] for c in v9.values()))
print("V9 invariants:", "PASS" if out["V9"]["PASS"] else "FAIL")

# V10 --------------------------------------------------------------------------
m2 = json.load(open(os.path.join(DATA, "step2_metadata.json")))
raw2 = pd.read_csv(os.path.join(DATA, "step2_raw_results.csv"))
units = [(lab, r, p, L, th) for (lab, r, p) in m2["rules"] for L in m2["Ls"] for th in m2["windows"][lab]]
offs, o = [], 0
for u in units:
    offs.append(o); o += m2["nrep"][str(u[3])]
main_ss = np.random.SeedSequence(m2["MASTER_SEED"]).spawn(2)[1]
seeds2 = main_ss.spawn(o)
v10 = []
for want in [("BD", 64, 30), ("BDSTICK 0.5", 128, 25), ("MIX 0.5", 64, 40), ("BDSTICK 0.2", 128, 10)]:
    i = next(k for k, u in enumerate(units) if u[0] == want[0] and u[3] == want[1]
             and u[4] == m2["windows"][want[0]][want[2]])
    lab, r, p, L, th = units[i]
    reps = [0, 1, 2]
    _, _, _, rows, _ = run_unit(lab, r, p, L, th, [seeds2[offs[i] + k] for k in reps])
    g = [row for row in rows if row[1] == "G"]
    ref = raw2[(raw2.rule == lab) & (raw2.L == L) & np.isclose(raw2.theta, th) & raw2.replica.isin(reps)]
    ref = ref.sort_values("replica")[FIELDS2].to_numpy(float)
    mine = np.array([row[5:] for row in g], float)
    same = ref.shape == mine.shape and np.allclose(ref, mine, rtol=1e-12, atol=1e-12)
    v10.append(dict(rule=lab, L=L, theta=th, replicas=reps, identical=bool(same)))
out["V10"] = dict(cases=v10, PASS=all(c["identical"] for c in v10))
print("V10 replay of Step 2 films:", "PASS" if out["V10"]["PASS"] else "FAIL", v10)

# V11 --------------------------------------------------------------------------
v11 = {}
seeds = iter(np.random.SeedSequence(20261107).spawn(10000))
for th in (1.28, 1.45):
    _, _, _, rows, _ = run_unit("RAND 3", "RAND", 3, 128, th, [next(seeds) for _ in range(300)])
    df = pd.DataFrame(rows, columns=["rule", "variant", "L", "theta", "replica"] + FIELDS2)
    stats = {}
    for q in ("P", "S_prime"):
        g = df[df.variant == "G"][q].to_numpy()
        for var in ("CSH", "LSH"):
            x = df[df.variant == var][q].to_numpy()
            z = (x.mean() - g.mean()) / np.sqrt(g.var(ddof=1) / len(g) + x.var(ddof=1) / len(x))
            stats[f"{q} {var} vs G"] = dict(G=float(g.mean()), shuffled=float(x.mean()), z=float(z))
    v11[f"theta={th}"] = stats
zs = [s["z"] for c in v11.values() for s in c.values()]
out["V11"] = dict(cases=v11, max_abs_z=float(np.max(np.abs(zs))), PASS=bool(np.max(np.abs(zs)) < 3))
print("V11 null test on RAND 3:", "PASS" if out["V11"]["PASS"] else "FAIL", f"max|z|={out['V11']['max_abs_z']:.2f}")
for k, c in v11.items():
    print("  ", k, {n: f"{s['G']:.4g} -> {s['shuffled']:.4g} (z={s['z']:+.2f})" for n, s in c.items()})

json.dump(out, open(os.path.join(DATA, "validation_step3.json"), "w"), indent=2)
print("ALL PASS" if all(out[k]["PASS"] for k in ("V9", "V10", "V11")) else "SOME CHECK FAILED")
