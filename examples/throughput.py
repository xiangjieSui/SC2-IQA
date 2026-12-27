"""Measure online SC² throughput for one CUDA model (Table C.2)."""
import argparse
import json
import time

import numpy as np
from PIL import Image

from sc2iqa import Scorer
from sc2iqa.benchmarks import native


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="Parent of LIVEC")
    parser.add_argument("--model", choices=["RN50", "ViT-L-14"], required=True)
    parser.add_argument("--weights")
    args = parser.parse_args()
    import torch

    torch.manual_seed(23)
    torch.set_num_threads(2)
    paths, _ = native("live_challenge", args.root)
    selected = np.random.default_rng(20261223).choice(len(paths), 550, replace=False)
    images = []
    for i in selected:
        with Image.open(paths[i]) as im:
            images.append(im.convert("RGB"))
    score = Scorer(args.model, weights=args.weights, device="cuda", fp16=True)
    for im in images[:50]:
        score(im)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(3):
        for im in images[50:]:
            start = time.perf_counter_ns()
            score(im)
            torch.cuda.synchronize()
            times.append((time.perf_counter_ns() - start) / 1e6)
    print(json.dumps(dict(model=args.model, device=torch.cuda.get_device_name(),
                          precision="fp16", fps=1000 / np.mean(times),
                          rounds_ms=np.reshape(times, (3, 500)).mean(1).tolist(),
                          peak_mib=torch.cuda.max_memory_allocated() / 2**20)))


if __name__ == "__main__":
    main()
