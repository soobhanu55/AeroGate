"""Counts what matters: damaged parts released by mistake, on impacts, impactors, plates and sizes the judge has never seen."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from model import OUT, Judge, folds, inputs, load, verdict
D = load(); X, _ = inputs(D); SIDE = np.sqrt(D.area.values); MAIN = np.where(D.set != "ASTM")[0]; ASTM = np.where(D.set == "ASTM")[0]

def run(job):
    name, a, b = job; j = Judge().fit(X.iloc[a], SIDE[a], D.cond.values[a])(X.iloc[b])
    j.insert(0, "test", name); j["part"], j["area"] = [f"{s} {n}" for s, n in zip(D.set.values[b], D.no.values[b])], D.area.values[b]; return j

def references(n):
    """Larger plates, when n of them have been through ultrasound first. 500 random choices of those n."""
    j = Judge().fit(X.iloc[MAIN], SIDE[MAIN], D.cond.values[MAIN]); rng = np.random.default_rng(n); r = []
    for _ in range(500 if n else 1):
        ref = rng.choice(ASTM, n, replace=False); b = np.setdiff1d(ASTM, ref); g = j(X.iloc[b], j.meet(X.iloc[ref], SIDE[ref]) if n else None); t = D.area.values[b]; go = verdict(g, 300) == "release"
        r.append((np.abs(g.estimate - t).mean(), (go & (t > 300)).sum(), (t > 300).sum(), (go & (t <= 300)).sum(), (t <= 300).sum()))
    r = np.array(r); e, miss, bad, free, good = r.sum(0)
    return {"reference plates": n, "error mm2": round(e / len(r)), "error, unlucky choice (95%)": round(np.quantile(r[:, 0], .95)), "released by mistake": f"{miss / bad:.1%}", "good parts released": f"{free / good:.0%}"}

if __name__ == "__main__":
    left = lambda col: [(MAIN[D[col].values[MAIN] != v], MAIN[D[col].values[MAIN] == v]) for v in D[col].values[MAIN][np.sort(np.unique(D[col].values[MAIN], return_index=True)[1])]]
    jobs = [(f"new impact {s}", MAIN[a], MAIN[b]) for s in range(3) for a, b in folds(D.cond.values[MAIN], 10, s)]
    jobs += [("new impactor shape", *s) for s in left("impactor")] + [("new plate type", *s) for s in left("set")] + [("larger plates, harder impacts", MAIN, ASTM)]
    with ProcessPoolExecutor(4) as p: r = pd.concat(p.map(run, jobs)); few = pd.DataFrame(p.map(references, (0, 1, 2, 4, 6, 8)))
    r.round(1).to_csv(OUT / "judged.csv", index=False); rows = []
    for t, g in r.groupby("test", sort=False):
        for limit in (130, 200, 300, 500):
            v, bad = verdict(g, limit), g.area > limit
            rows.append({"test": t, "limit": limit, "parts": len(g), "too damaged": bad.sum(), "released by mistake": ((v == "release") & bad).sum(), "good parts released": f"{((v == 'release') & ~bad).sum() / (~bad).sum():.0%}",
                         "held": (v == "hold").sum(), "held but good": ((v == "hold") & ~bad).sum(), "unknown": f"{g.unknown.mean():.0%}", "error mm2": round((g.estimate - g.area).abs().mean())})
    t = pd.DataFrame(rows); t.to_csv(OUT / "evaluation.csv", index=False); print(t.to_string(index=False))
    few.to_csv(OUT / "reference_plates.csv", index=False); print(few.to_string(index=False))
