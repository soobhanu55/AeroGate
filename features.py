"""Describe the surface of every part after the impact with a few physical numbers. Writes results/features.csv."""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
from xl import rows

DATA, OUT = Path(__file__).parent / "data", Path(__file__).parent / "results"
SKIP = {("C24", "25"): "ultrasound picture has a scan error next to the damage"}

def grid(z, mm):
    """Average the scan to about 0.19 mm between points."""
    n = max(1, round(.19 / mm)); h, w = z.shape[0] // n, z.shape[1] // n
    z = np.nan_to_num(z, nan=float(np.nanmedian(z))).astype("f8")
    return z[:h * n, :w * n].reshape(h, n, w, n).mean((1, 3)), n * mm

def describe(z, mm):
    """z: surface height in mm, pushed in = positive. mm: point distance."""
    z, k = grid(z, mm)
    y, x = np.indices(z.shape) * k; cy, cx = z.shape[0] * k / 2, z.shape[1] * k / 2
    u, v = (y - cy) / 40, (x - cx) / 40; far = (np.hypot(y - cy, x - cx) > 20) & (np.hypot(y - cy, x - cx) < 38)
    A = np.stack([np.ones_like(u), u, v, u * u, v * v, u * v, u**3, v**3, u * u * v, u * v * v], -1)
    z = z - A @ np.linalg.lstsq(A[far], z[far], rcond=None)[0]   # take away the natural bend of the plate
    s = cv2.GaussianBlur(z, (0, 0), 1.5); near = np.hypot(y - cy, x - cx) < 9
    i = np.argmax(np.where(near, np.abs(s), 0)); py, px = np.unravel_index(i, s.shape); r = np.hypot(y - py * k, x - px * k)
    zone = r < 18; a = k * k; noise = s[far].std(); gy, gx = np.gradient(s, k); slope = np.hypot(gy, gx)
    fine = np.abs(z - cv2.GaussianBlur(z, (0, 0), 4))
    d = {"depth": s[zone].max(), "raised": -s[zone].min(), "dent_volume": s[zone].clip(0).sum() * a, "raised_volume": -s[zone].clip(max=0).sum() * a,
         "slope": np.percentile(slope[zone], 99.5), "rough": fine[zone].mean(), "ring": fine[(r > 7) & (r < 12)].mean(), "noise": noise}
    for t in (.01, .03, .1): d[f"dent_{t}"] = (zone & (s > t)).sum() * a; d[f"raised_{t}"] = (zone & (s < -t)).sum() * a
    for lo, hi in ((0, 2), (2, 4), (4, 7), (7, 11), (11, 16)): d[f"h_{lo}"] = s[(r >= lo) & (r < hi)].mean()
    return d

def one(job):
    s, x, area = job; n = x["C"]; f = DATA / "surface" / s / (f"Q24-{n}astm-after.npy" if s == "ASTM" else f"{s.lower()}-{n}-after.npy")
    if area is None or not f.exists() or (s, n) in SKIP: return None
    z = np.load(f); size = (97.985, 147.988) if s == "ASTM" else (78.933, 78.933)
    return {"set": s, "no": n, "plies": int(x["B"]), "quasi": int(x["A"].lower() == "q"), "impactor": x["D"], "energy": round(float(x["E"]), 1), "area": area,
            **{k: round(float(v), 5) for k, v in describe(z, size[0] / z.shape[0]).items()}}

if __name__ == "__main__":
    area = {(r["set"], r["no"]): float(r["area"]) for r in csv.DictReader(open(OUT / "damage.csv"))}
    jobs = [(s, x, area.get((s, x["C"]))) for s in ("C8", "C24", "Q16", "Q24", "ASTM") for x in rows(next((DATA / "raw" / s).glob("*.xlsx")))[1:]]
    with ProcessPoolExecutor(4) as p: out = list(p.map(one, jobs, chunksize=8))
    print("left out:", [(j[0], j[1]["C"]) for j, o in zip(jobs, out) if not o]); out = [o for o in out if o]
    with open(OUT / "features.csv", "w", newline="") as f: w = csv.DictWriter(f, out[0]); w.writeheader(); w.writerows(out)
    print(len(out), "parts")
