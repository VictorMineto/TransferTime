from time import perf_counter as clock
import torch, numpy as np
from ..models import models, mmd
from ..data import L, H, norm, windows


def tensor(df, p=100, part="train"):
    return torch.from_numpy(norm(windows(df, p, part)[0])[0])


def build(net, seed, method, state=None):
    torch.manual_seed(seed)
    m = models[net]()
    if state is not None:
        m.load_state_dict(state)
    if method == "zero":
        m.requires_grad_(False).eval()
    if method == "frozen":
        m.requires_grad_(False)
        for h in m.heads():
            h.reset_parameters()
            h.requires_grad_(True)
    return m


def predict(m, x):
    with torch.no_grad():
        return torch.cat([m(z) for z in x.split(128)])


def train(m, w, method, steps, seed, batch, source=None, val=None):
    tune = method in ["fine", "mmd", "control"]
    opt = torch.optim.AdamW(
        filter(lambda z: z.requires_grad, m.parameters()), lr=0.0003 if tune else 0.001
    )
    rng = np.random.default_rng(seed)
    extra = np.random.default_rng(seed + 1000)

    def sample(t, g):
        return t[g.integers(len(t), size=batch), g.integers(t.size(1), size=batch)]

    history = []
    best = float("inf")
    sigma = None
    if source is not None:
        with torch.no_grad():
            z = m.encode(
                torch.cat(
                    [
                        t.flatten(0, 1)[:: max(1, t.numel() // 120 // 128)][:128, :L]
                        for t in (w, source)
                    ]
                )
            )
            sigma = max(1e-5, torch.pdist(z).median().item())
    for step in range(1, steps + 1):
        xy = sample(w, rng)
        x = xy[:, :L]
        y = xy[:, L:]
        opt.zero_grad(set_to_none=True)
        mae = (m(x) - y).abs().mean()
        loss = mae
        pen = 0.0
        if source is not None:
            stat = mmd(m.encode(x), m.encode(sample(source, extra)[:, :L]), sigma)
            loss = loss + (0.1 if method == "mmd" else 0) * stat
            pen = stat.item()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        valid = None
        if val is not None and (step % 50 == 0 or step == steps):
            v = val.flatten(0, 1)
            valid = (predict(m, v[:, :L]) - v[:, L:]).abs().mean().item()
            if valid < best:
                best = valid
                selected = {k: z.clone() for k, z in m.state_dict().items()}
        history.append([step, mae.item(), valid, pen])
    if val is not None:
        m.load_state_dict(selected)
    return history, sigma
