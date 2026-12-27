"""Paired open_clip GELU / QuickGELU check (CUDA). No weight fitting."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from open_clip.transformer import QuickGELU

from sc2iqa.benchmarks import native, manifest, TESTS
from sc2iqa.encoders import Encoder


def read(path):
    with Image.open(path) as f:
        im = f.convert("RGB")
    if min(im.size) > 448:
        im = im.resize(tuple(round(d * 448 / min(im.size)) for d in im.size),
                       Image.Resampling.LANCZOS)
    return im


def save(file, **values):
    file.parent.mkdir(exist_ok=True, parents=True)
    tmp = file.with_suffix(".part.npz")
    np.savez(tmp, **values)
    tmp.replace(file)


def extract(args, bb):
    encs = {}
    for mode in ("quick", "gelu"):
        enc = Encoder(bb, device="cuda", weights=args.weights / (bb + ".pt"), fp16=True)
        if mode == "quick":
            names = [n for n, layer in enc.net.named_modules() if isinstance(layer, torch.nn.GELU)]
            assert len(names) == (12 if bb == "RN50" else 36), names
            assert sum(n.startswith("visual.") for n in names) == (0 if bb == "RN50" else 24)
            for n in names:
                enc.net.set_submodule(n, QuickGELU())
        encs[mode] = enc
    out = args.cache / bb
    tq, tg = [v.text() for v in encs.values()]
    save(out / "text.npz", quick=tq, gelu=tg)
    print(bb, "text cosine", tq @ tg, flush=True)
    paths, _ = native("tid2013", args.root)
    refs = {p.name.lower(): p for p in (args.root/"TID2013/reference_images").iterdir()}
    source = dict(tid2013=paths, pristine=[refs[f"i{i:02d}.bmp"] for i in range(1, 26)])
    for ds in (*source, *TESTS):
        if ds in source:
            paths, y = source[ds], None
        else:
            paths, y = (manifest(args.manifests / (ds + ".csv")) if args.manifests
                        else native(ds, args.root))
            assert len(paths) == TESTS[ds]
        start = time.monotonic()
        with ThreadPoolExecutor(max_workers=6) as pool:
            def submit(i):
                block = paths[i:i+128]
                ids = [str(p) for p in block]
                file = out/ds/f"{i:05d}.npz"
                if file.exists():
                    with np.load(file) as f:
                        np.testing.assert_array_equal(f["ids"], ids)
                    return None
                old = bb == "RN50" and args.rn_cache and ds in TESTS
                jobs = [] if old else [pool.submit(read, p) for p in block]
                return file, ids, jobs
            job = submit(0)
            for i in range(0, len(paths), 128):
                item = job
                if i+128 < len(paths):
                    job = submit(i+128)
                if item is None:
                    continue
                file, ids, jobs = item
                values = {}
                if y is not None:
                    values["y"] = y[i:i+128]
                if not jobs:
                    with np.load(args.rn_cache/ds/file.name) as f:
                        np.testing.assert_array_equal(f["ids"], ids)
                        values["shared"] = f[bb]
                else:
                    ims = [j.result() for j in jobs]
                    for mode, enc in encs.items():
                        if bb == "RN50" and mode == "gelu":
                            continue
                        z = enc.half_views(ims, args.batch_size).cpu().numpy()
                        if not np.isfinite(z).all():
                            raise ValueError(f"Nonfinite features: {ds} {i} {mode}")
                        values["shared" if bb == "RN50" else mode] = z
                save(file, ids=ids, **values)
                if not i % 1024 or i+128 >= len(paths):
                    print(bb, ds, i+len(ids), "/", len(paths), round(time.monotonic()-start,1), "s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "cache", "root", "manifests", "rn-cache"):
        ap.add_argument("--"+key, type=Path, required=key in ("weights", "cache", "root"))
    ap.add_argument("--batch-size", type=int, default=40)
    ap.add_argument("--models", nargs="+", default=["ViT-L-14", "RN50"])
    args = ap.parse_args()
    for bb in args.models:
        extract(args, bb)
        torch.cuda.empty_cache()
