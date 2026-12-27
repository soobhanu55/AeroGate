"""A small neural network that looks at the whole surface instead of our chosen numbers. Same tests as compare.py."""
import cv2, numpy as np, torch
from torch import nn
from features import DATA, describe, grid
from model import OUT, Judge, folds, inputs, load

SIZE, HALF, DEV = 72, 18, "cuda" if torch.cuda.is_available() else "cpu"

def patch(p):
    """36 x 36 mm around the impact, flattened, on a scale where 0.005 mm and 0.5 mm are both visible."""
    astm = p.set == "ASTM"; z = np.load(DATA / "surface" / p.set / (f"Q24-{p.no}astm-after.npy" if astm else f"{p.set.lower()}-{p.no}-after.npy"))
    z, k = grid(z, (97.985 if astm else 78.933) / z.shape[0]); y, x = np.indices(z.shape) * k; cy, cx = z.shape[0] * k / 2, z.shape[1] * k / 2
    r = np.hypot(y - cy, x - cx); u, v = (y - cy) / 40, (x - cx) / 40; far = (r > 20) & (r < 38)
    A = np.stack([np.ones_like(u), u, v, u * u, v * v, u * v, u**3, v**3, u * u * v, u * v * v], -1); z = z - A @ np.linalg.lstsq(A[far], z[far], rcond=None)[0]
    s = np.where(r < 9, np.abs(cv2.GaussianBlur(z, (0, 0), 1.5)), 0); py, px = np.unravel_index(s.argmax(), s.shape); h = round(HALF / k)
    z = np.pad(z, h, mode="edge")[py:py + 2 * h, px:px + 2 * h]
    return np.arcsinh(cv2.resize(z, (SIZE, SIZE), interpolation=cv2.INTER_AREA) / .005).astype("f4")

class Net(nn.Module):
    def __init__(self):
        super().__init__(); c = [1, 16, 32, 48, 64]
        self.see = nn.Sequential(*[m for a, b in zip(c, c[1:]) for m in (nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2))])
        self.say = nn.Sequential(nn.Linear(64 * 2 + 3, 48), nn.ReLU(), nn.Dropout(.3), nn.Linear(48, 1))
    def forward(self, x, plate):
        f = self.see(x); return self.say(torch.cat([f.amax((2, 3)), f.mean((2, 3)), plate], 1)).squeeze(1)

def learn(img, plate, side, seed, epochs=150):
    torch.manual_seed(seed); net = Net().to(DEV); n = len(side); mean, sd = side.mean(), side.std()
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=.02); plan = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, epochs * -(-n // 32))
    for _ in range(epochs):
        for i in torch.randperm(n, device=DEV).split(32):
            if len(i) < 2: plan.step(); continue
            x = torch.rot90(img[i], int(torch.randint(4, (1,))), (2, 3)); x = x.flip(3) if torch.rand(1) < .5 else x   # damage size does not depend on the direction
            x = x + .1 * torch.randn_like(x); x = x.roll([int(v) for v in torch.randint(-3, 4, (2,))], (2, 3))
            loss = nn.functional.smooth_l1_loss(net(x, plate[i]), (side[i] - mean) / sd); opt.zero_grad(); loss.backward(); opt.step(); plan.step()
    net.eval(); return lambda x, p: net(x, p) * sd + mean

@torch.no_grad()
def ask(f, x, p): return torch.stack([f(torch.rot90(x, k, (2, 3)), p) for k in range(4)]).mean(0).cpu().numpy()

if __name__ == "__main__":
    d = load(); X, _ = inputs(d); side = np.sqrt(d.area.values); main = np.where(d.set != "ASTM")[0]; big = np.where(d.set == "ASTM")[0]
    img = np.stack([patch(p) for p in d.itertuples()])[:, None]; plate = np.stack([d.plies / 8 - 2, d.quasi, (d.plies / 8 - 2) * d.quasi], 1).astype("f4")
    T = [torch.tensor(v, device=DEV) for v in (img, plate, side.astype("f4"))]
    def both(a, b):
        ia, ib = torch.tensor(a, device=DEV), torch.tensor(b, device=DEV); mu, s = T[0][ia].mean(), T[0][ia].std(); im = (T[0] - mu) / s
        net = np.mean([ask(learn(im[ia], T[1][ia], T[2][ia], k), im[ib], T[1][ib]) for k in range(3)], 0)
        return net, np.sqrt(Judge().fit(X.iloc[a], side[a], d.cond.values[a])(X.iloc[b]).estimate.values)
    def show(name, n, g, t):
        for who, p in (("Gaussian process", g), ("neural network", n), ("average of both", (n + g) / 2)):
            print(f"{name:20s} {who:18s} off by {np.abs(p.clip(0)**2 - t**2).mean():4.0f} mm2   R2 {1 - ((p - t)**2).sum() / ((t - t.mean())**2).sum():.2f}", flush=True)
    for name, group in (("new impact", d.cond), ("new impactor shape", d.impactor), ("new plate type", d.set)):
        n, g = np.zeros(len(d)), np.zeros(len(d))
        for a, b in folds(group.values[main], min(10, group.iloc[main].nunique()), 0): n[main[b]], g[main[b]] = both(main[a], main[b])
        show(name, n[main], g[main], side[main])
    show("larger plates", *both(main, big), side[big])
