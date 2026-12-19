"""Optional Scania plan replay. Requires private B10 inputs and checkpoints, writes only aggregates."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from sklearn.metrics import silhouette_score
from sksurv.nonparametric import CensoringDistributionEstimator
from sksurv.util import Surv
import torch

HERE = Path(__file__).resolve().parent
LAND = HERE.parents[1] / "landmarks"
SEEDS = (1, 2, 42)
sys.path[:0] = [str(LAND / p) for p in ("b7", "b6", "b10", "r2_07")] + [str(LAND.parents[1])]
from data7 import BASE, block, a
import fit10
from predict7 import canonicalize, channels


def load_plan(store):
    d = block("plan", True)
    with np.load(store / "plan.npz") as source:
        for name in ("id", "age", "valid", "u", "event"):
            np.testing.assert_array_equal(d[name], source[name])
    with np.load(BASE / "plan.npz") as extra:
        for name in ("id", "age"):
            np.testing.assert_array_equal(d[name], extra[name])
        patches = canonicalize(*channels(d["x"], extra["x"], d["valid"]))
    return d, patches


def forced(net, x, mask, offset):
    """Record routing and run each adapter on exactly the same fused input."""
    seen = []
    route = net.moe.forward_routed

    def observe(module, args, output):
        seen.append((args[0], output))

    def capture(features, prob):
        seen.append((features, prob))
        return route(features, prob)

    hook = net.sem_encoder.register_forward_hook(observe)
    try:
        with patch.object(net.moe, "forward_routed", capture):
            out, z = fit10.b.dual.b.base.forward(net, "V2", x, mask, offset)
    finally:
        hook.remove()
    (h, sem), (fused, prob) = seen
    r = out["top1"].reshape(-1)
    torch.testing.assert_close(prob.argmax(-1).reshape(len(x), -1), r[:, None].expand_as(mask))
    torch.testing.assert_close(sem["router_logits"].argmax(1), r)
    logits = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for col in range(3):
            force = torch.zeros_like(prob)
            force[:, col] = 1
            feat = route(fused, force).reshape(len(x), mask.shape[1], -1)
            pred = net.head_hazard((feat * out["pool_weights"].unsqueeze(-1)).sum(1))
            logits.append(pred.float() + offset)

    def survival(t):
        return torch.nn.functional.logsigmoid(-t.double()).cumsum(-1).exp().cpu().numpy()

    return dict(S=survival(z), F=survival(torch.stack(logits, 1)), r=r.cpu().numpy(),
                t=out["teacher_target"].reshape(-1).cpu().numpy(),
                H=h.float().cpu().numpy(), Z=sem["z_reprog"].float().cpu().numpy(),
                B=sem["z_sem"].float().cpu().numpy()), sem["pilot_emb"].float().cpu().numpy()


def unit(x):
    x = x.astype(float)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def metrics(seed, d, q, prototypes, censoring, rows):
    r, t, F = q["r"], q["t"], q["F"]
    u, e = d["u"], d["event"]
    idx = np.arange(len(u))
    hit = e & (u <= 120)
    cut = np.searchsorted(a.END, u)
    before = np.concatenate([np.ones((len(u), 3, 1)), F], axis=-1)[idx, :, cut]
    end = F[idx, :, cut.clip(max=9)]
    loss = -np.log(np.where(hit[:, None], before - end, end))
    gt = censoring.predict_proba(a.END)
    gy = censoring.predict_proba(np.minimum(u, 121.))
    y = np.minimum(u, 121.)[:, None]
    error = (F**2 * ((y <= a.END) & hit[:, None])[:, None, :] / gy[:, None, None]
             + (1-F)**2 * (y > a.END)[:, None, :] / gt)
    ibs = trapezoid(error, a.END, axis=-1) / 108
    mu = a.restricted_mean(F.reshape(-1, 10)).reshape(len(u), 3)
    for group, keep in (("all", t >= 0), ("disagree", t != r)):
        rs, ts = (a.simple(-mu[idx, label][keep], u[keep], e[keep]) for label in (r, t))
        _, pairs = a.matrices(u[keep], e[keep])
        rows["student"].append(dict(seed=seed, group=group, n=keep.sum(), events=hit[keep].sum(),
                                    pairs=pairs.sum(), R=rs, T=ts, delta=rs-ts))
    for label in ("012", "01", "02", "12"):
        part = np.isin(t, list(map(int, label)))
        values = {k: silhouette_score(q[k][part].astype(float), t[part], metric="cosine")
                  for k in "HZB"}
        rows["silhouette"].append(dict(seed=seed, classes="T"+label, **values))
    cosine = unit(q["Z"]) @ unit(prototypes).T
    for j in range(3):
        teacher, actual = t == j, r == j
        align = dict(seed=seed, teacher=j, n=teacher.sum())
        forced_scores = dict(seed=seed, route=j, n=actual.sum())
        for h in range(3):
            align[f"P{h}"] = cosine[teacher, h].mean()
            align[f"R{h}"] = (r[teacher] == h).mean()
            align[f"N{h}"] = (r[teacher] == h).sum()
            forced_scores[f"NLL{h}"] = loss[actual, h].mean()
            forced_scores[f"IBS{h}"] = ibs[actual, h].mean()
        rows["alignment"].append(align)
        rows["matrix"].append(forced_scores)
    return dict(NLL=loss[idx, r].mean(), teacher_NLL=loss[idx, t].mean(),
                IBS=ibs[idx, r].mean(), teacher_IBS=ibs[idx, t].mean())


@torch.no_grad()
def main(store, dest, follow):
    d, (x, mask) = load_plan(store)
    with np.load(store / "scale.npz") as s:
        center, scale = (torch.tensor(s[k], device="cuda") for k in ("center", "scale"))
    with np.load(store / "train0.npz") as train:
        censoring = CensoringDistributionEstimator().fit(Surv.from_arrays(train["event"], train["u"]))
    net, _ = fit10.make("Coord", None, center, scale, False)
    net.cuda()
    tables = {k: [] for k in ("student", "silhouette", "alignment", "matrix", "loss")}
    routes = []
    teacher = None
    for seed in SEEDS:
        root = store / "SGS-MoE" / str(seed)
        info = json.loads((root / "verified.json").read_text())
        checkpoint = torch.load(root / "best.pt", map_location="cpu", weights_only=True)
        assert checkpoint["seed"] == seed and checkpoint["model"] == "SGS-MoE"
        assert checkpoint["epoch"] == info["epoch"] == 1 + np.argmax(info["history"])
        assert hashlib.sha256((root / "plan.npz").read_bytes()).hexdigest() == info["files"]["plan"]
        fit10.restore(net, True, checkpoint)
        net.eval()
        parts = []
        for i, m in zip(x.split(128), mask.split(128)):
            stats, prototypes = forced(net, i, m, checkpoint["offset"].cuda())
            parts.append(stats)
        q = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        with np.load(root / "plan.npz") as ref:
            for name in ("id", "age"):
                np.testing.assert_array_equal(d[name], ref[name])
            original = q["F"][np.arange(len(x)), q["r"]]
            err = max(abs(q["S"] - v).max() for v in (checkpoint["plan"].numpy(), ref["S"], original))
            np.testing.assert_allclose(err, 0, rtol=0, atol=1e-6)
        if teacher is not None:
            np.testing.assert_array_equal(teacher, q["t"])
        teacher = q["t"]
        routes.append(q["r"])
        vals = metrics(seed, d, q, prototypes, censoring, tables)
        tables["loss"].append(dict(seed=seed, epoch=info["epoch"], err=err, **vals))
        print("Replayed", seed, "maximum curve error", err, flush=True)
    if follow:
        from future import evaluate
        tables.update(evaluate(d, teacher, np.stack(routes)))
    dest.mkdir(exist_ok=True, parents=True)
    for name, values in tables.items():
        pd.DataFrame(values).to_csv(dest / f"{name}.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=Path.home() / "sgs_stage2_single_v1")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--future", action="store_true", help="Also score later training-file observations.")
    args = p.parse_args()
    if args.output.resolve().is_relative_to(HERE):
        p.error("Choose a directory outside the reference bundle.")
    main(args.store, args.output, args.future)