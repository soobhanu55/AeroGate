"""Hidden damage area of every part, read from the colours of the ultrasound pictures. Writes results/damage.csv."""
import csv, re
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ni

RAW = Path(__file__).parent / "data/raw"
REACH = 36   # mm around the impact that is searched
# Pictures with two parts: width in mm as printed on the scale, impact point (x, y) of the left and the right part in pixels
PAIRS = {"C24/c24-11and12": (165, 207, 221, 630, 213), "C24/c24-13and16": (163.8, 199, 219, 601, 219), "C24/c24-14and15": (165, 203, 215, 617, 215),
         "C24/c24-17and18": (165, 207, 215, 615, 203), "C24/c24-1and4": (163.8, 201, 217, 632, 223), "C24/c24-20and21": (163.8, 209, 207, 619, 217),
         "C24/c24-24and25-2": (129.9, 124, 103, 630, 108), "C24/c24-2and3": (165, 209, 207, 627, 203), "C24/c24-5and6": (165, 215, 217, 630, 221),
         "C24/c24-7and10": (163.8, 201, 221, 615, 213), "C24/c24-8and9": (165, 211, 217, 638, 221), "C8/c8-10and12": (174.9, 205, 213, 650, 215),
         "C8/c8-13and16": (163.8, 205, 217, 621, 217), "C8/c8-14and15": (165, 209, 227, 617, 227), "C8/c8-17and18": (165, 209, 215, 621, 215),
         "C8/c8-1and4": (163.8, 197, 223, 627, 219), "C8/c8-2and3": (165, 217, 223, 638, 221), "C8/c8-5and6": (165, 215, 223, 623, 221),
         "C8/c8-7and11": (163.8, 213, 225, 669, 223), "C8/c8-8and9": (165, 211, 223, 632, 223)}

def damage(a, mm, centre, reach=REACH):
    """a: RGB plot of one part, mm: size of a pixel, centre: (y, x). Returns area in mm2, cut off by the view?, mask."""
    a = a.astype(float); white = (a > 250).all(2)
    out = np.zeros_like(white); out[white.mean(1) > .9] = True; out[:, white.mean(0) > .9] = True   # never scanned
    v = (a[..., 0] - a[..., 2]) + (a[..., 0] - a[..., 1]).clip(0) * 1.5   # blue < grey < yellow < red as one number
    y, x = np.indices(white.shape); r = np.hypot(y - centre[0], x - centre[1]) * mm
    far = np.where((r > 22) & ~white, v, np.nan)
    with np.errstate(all="ignore"):
        import warnings; warnings.simplefilter("ignore", RuntimeWarning)
        col = np.nan_to_num(np.nanmedian(far, 0)); row = np.nan_to_num(np.nanmedian(far - col, 1))
    d = np.where(white, 999, np.abs(v - col - row[:, None]))
    calm = d[(r > 24) & (r < 34) & ~white & ~out]
    near = (r < reach) & ~out
    limit = max(45, 5 * np.median(calm), min(80, 1.2 * np.percentile(calm, 97)))
    m = (ni.uniform_filter((d > limit).astype(float), 3) > .5) & near
    lab, n = ni.label(m, np.ones((3, 3))); strong = ni.maximum(ni.uniform_filter(d, 5), lab, range(1, n + 1)) if n else []
    m = np.isin(lab, [i + 1 for i in range(n) if strong[i] > 1.5 * limit])   # faint webs without a clear core are noise
    m = ni.binary_closing(m, iterations=max(1, int(1.2 / mm))) & near
    lab, n = ni.label(m)
    if n:
        k = range(1, n + 1); size = ni.sum(m, lab, k) * mm * mm; dist = ni.minimum(r, lab, k)
        m = np.isin(lab, [i for i, s, q in zip(k, size, dist) if s > 1 and q < 14])
    lab, n = ni.label(ni.binary_fill_holes(m) & ~m); size = ni.sum(lab > 0, lab, range(1, n + 1)) * mm * mm
    m |= np.isin(lab, [i + 1 for i in range(n) if size[i] < 40])   # the healthy middle of a ring stays healthy
    rim = np.ones_like(m); rim[3:-3, 3:-3] = False
    return m.sum() * mm * mm, bool((m & (rim | (r > reach - 1) | ni.binary_dilation(out, iterations=3))).any()), m

def parts():
    """Every part as (set, number, plot, mm per pixel, impact point)."""
    for f in sorted(RAW.glob("*/*.jpg")):
        a, s, key = np.asarray(Image.open(f).convert("RGB")), f.parent.name, f"{f.parent.name}/{f.stem}"
        if key in PAIRS:
            w, *c = PAIRS[key]; a = a[35:388 if "24and25" not in key and "10and12" not in key else 335 if "24and25" in key else 367, 33:815]; k = w / 782
            gap = 250 + int((a > 250).all(2)[:, 250:500].mean(0).argmax()); lr = re.search(r"-(\d+)and(\d+)", key).groups()
            yield s, lr[0], a[:, :gap], k, (c[1] - 35, c[0] - 33)
            yield s, lr[1], a[:, gap:], k, (c[3] - 35, c[2] - 33 - gap)
        elif s == "ASTM": yield s, re.search(r"-(\d+)", key)[1], a[36:677, 44:466], 105 / 455, (320, 211)
        else:
            w = 706 if f.stem == "C8-6t" else 670
            yield s, key.split("-")[1], a[35:705, 33:33 + w], 75 / 670, (335, w / 2)

if __name__ == "__main__":
    rows, tiles = [], []
    for s, n, a, k, c in parts():
        area, cut, m = damage(a, k, c, 13 if (s, n) == ("C24", "25") else REACH)   # its picture has a scan error close by
        rows.append((s, n, round(area, 1), int(cut)))
        b = a.copy(); b[m ^ ni.binary_erosion(m, iterations=2)] = (255, 0, 255)
        t = Image.fromarray(b); q = 190 / max(t.size); tiles.append((f"{s} {n}  {area:.0f}{' CUT' if cut else ''}", t.resize((int(t.width * q), int(t.height * q)))))
    with open(Path(__file__).parent / "results/damage.csv", "w", newline="") as f: csv.writer(f).writerows([("set", "no", "area", "cut"), *rows])
    for p in range(0, len(tiles), 60):
        W = Image.new("RGB", (10 * 195, 6 * 208), "white"); D = ImageDraw.Draw(W)
        for j, (t, im) in enumerate(tiles[p:p + 60]): W.paste(im, (j % 10 * 195, j // 10 * 208 + 14)); D.text((j % 10 * 195 + 3, j // 10 * 208 + 1), t, fill="black")
        W.save(RAW.parent / f"check{p // 60}.png")
    print(len(rows), "parts, cut:", [r[:3] for r in rows if r[3]], "zero:", [r[:2] for r in rows if r[2] < 1])
