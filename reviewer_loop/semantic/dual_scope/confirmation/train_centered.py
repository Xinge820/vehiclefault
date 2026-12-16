"""Opt-in B2 H120 training. Keep the original B2 runner, artifacts and defaults intact."""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "centered"))
from fit import center, b, DATA
from offset import estimate, survival, time, load
from check_roles import predict

SEEDS = (3, 4, 5)
WIDTH = 202
BUILD = b.model

def directory(root, arm, seed):
    return root / arm / "fits" / "H120" / f"run{seed}"

def inputs(net, tr):
    with torch.no_grad():
        net.eval()
        values = []
        for x, m in zip(tr[0].split(b.base.BATCH), tr[1].split(b.base.BATCH)):
            _, z = b.base.forward(net, "V2", x, m, x.new_zeros(10))
            values.append(z.cpu())
    return torch.cat(values)

def checkpoint(path):
    return torch.load(path / "model.pt", map_location="cpu", weights_only=True)

def record(path):
    return json.loads((path / "verified.json").read_text())

def initialize(seed, tr):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    net = BUILD(WIDTH, 10, tr[0])
    assert not any(p.requires_grad for p in net.sem_encoder.backbone.parameters())
    initial = {k: v.detach().clone() for k,v in net.state_dict().items()
               if not k.startswith("sem_encoder.backbone.")}
    return net, initial, torch.get_rng_state(), torch.cuda.get_rng_state()

def run_pair(root, seed, d, tr, va, sha):
    net, initial, cpu, gpu = initialize(seed, tr)
    hashes = {}
    for arm in ("Base", "Center"):
        path = directory(root, arm, seed)
        def factory(width, bins, train=None):
            assert (width, bins) == (WIDTH, 10)
            net.zero_grad(set_to_none=True)
            load(net, {"state": initial})
            torch.set_rng_state(cpu)
            torch.cuda.set_rng_state(gpu)
            if train is not None:
                params = [p for p in net.parameters() if p.requires_grad]
                hashes["initial"] = b.digest(params)
                if arm == "Center":
                    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                        hashes.update(center(net.rformer, train, tr[1]))
                    hashes["adjusted"] = b.digest(params)
                    (path / "init.json").write_text(json.dumps(hashes, indent=2))
            return net
        print("FIT", arm, seed, flush=True)
        # The frozen BGE and the unmodified B2 epoch loop are shared. Each fit
        # restores all other tensors and RNG states and builds a fresh optimizer.
        with patch.object(b, "model", factory), patch.object(b, "HERE", root / arm):
            b.run(d, tr, va, "H120", seed, WIDTH, sha)
        meta = record(path)
        assert meta["data_sha256"] == sha and meta["seed"] == seed
        assert meta["epoch"] == np.argmax(meta["history"]) + 1
        assert meta["replay_max"] < 1e-6
        if arm == "Base":
            ref = meta
        else:
            init = json.loads((path / "init.json").read_text())
            assert init["initial"] == ref["initial"] and init["adjusted"] == meta["initial"]
            n = min(len(ref["orders"]), len(meta["orders"]))
            assert n >= 6 and ref["orders"][:n] == meta["orders"][:n]
    out = directory(root, "Center_O", seed)
    if (out / "verified.json").is_file():
        assert record(out)["data_sha256"] == sha
        return
    out.mkdir(parents=True, exist_ok=True)
    for arm in ("Base", "Center"):
        path = directory(root, arm, seed)
        ck = checkpoint(path)
        load(net, ck)
        z = inputs(net, tr)
        before = float(time(survival(z, ck["offset"])).mean())
        if arm == "Base":
            target = before
    delta = estimate(z, ck["offset"], target)
    new_offset = ck["offset"] + delta
    after = float(time(survival(z, new_offset)).mean())
    assert abs(after - target) < 1e-5
    info = dict(variant="Center_O", data_sha256=sha, seed=seed, epoch=ck["epoch"],
                reference=target, before=before, after=after, shift=delta)
    torch.save(dict(ck, offset=new_offset), out / "model.pt")
    (out / "train.json").write_text(json.dumps(info, indent=2))
    s, r, t = b.evaluate(net, va, new_offset.cuda())
    for arm in ("Base", "Center"):
        with np.load(directory(root,arm,seed) / "val.npz") as p:
            np.testing.assert_array_equal(p["id"], d["val_id"])
            np.testing.assert_array_equal(p["age"], d["val_age"])
            np.testing.assert_array_equal(p["teacher"], t)
            if arm == "Center":
                np.testing.assert_array_equal(p["router"], r)
    np.savez(out / "val.npz", S=s, id=d["val_id"], age=d["val_age"], router=r,
             teacher=t, edges=ck["edges"], epoch=ck["epoch"])
    saved = checkpoint(out)
    load(net, saved)
    replay, routes = predict(net, "Base", saved["offset"].cuda(), d["val_x"], d["val_valid"], seed)
    np.testing.assert_allclose(replay, s, atol=1e-6, rtol=1e-6)
    np.testing.assert_array_equal(routes, r)
    info.update(replay_max=float(abs(replay-s).max()), route_mismatch=0)
    (out / "verified.json").write_text(json.dumps(info, indent=2))
    print("PAIRED", seed, info, flush=True)

if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--output", type=Path, default=HERE / "runs")
    cli.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = cli.parse_args()
    sha = hashlib.sha256(DATA.read_bytes()).hexdigest()
    with np.load(DATA) as d:
        assert set(d["train_id"]).isdisjoint(d["val_id"])
        assert d["train_x"].shape == (13708,32,WIDTH)
        tr = b.base.cohort(d,"train","V2")
        va = b.base.cohort(d,"val","V2")
        for seed in args.seeds:
            run_pair(args.output, seed, d, tr, va, sha)
            torch.cuda.empty_cache()
