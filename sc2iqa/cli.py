"""Command-line interface for scoring, calibration and benchmark evaluation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from . import Direction, calibrate
from .benchmarks import TESTS, manifest, native
from .encoders import Encoder, MODELS, inference_settings


def _parser():
    parser = argparse.ArgumentParser(prog="sc2", description="Self-Calibration by Comparison")
    commands = parser.add_subparsers(dest="action", required=True)
    for action, help_text in (
        ("score", "Score individual photos, without a calibration dataset"),
        ("calibrate", "Fit a direction on TID2013 or grouped images"),
        ("evaluate", "Measure SRCC and PLCC on a native dataset or CSV"),
    ):
        p = commands.add_parser(action, help=help_text)
        p.add_argument("--model", choices=MODELS, default="RN50")
        p.add_argument("--weights", type=Path, help="Local checkpoint file or model directory")
        p.add_argument("--device", help="cpu, cuda or cuda:N (default: auto)")
        precision = p.add_mutually_exclusive_group()
        precision.add_argument("--fp16", dest="fp16", action="store_true",
                               help="Use FP16 (default for RN50 and ViT-L-14 on CUDA)")
        precision.add_argument("--fp32", dest="fp16", action="store_false",
                               help="Use the FP32 encoder and reference scoring path")
        p.set_defaults(fp16=None)
        p.add_argument("--batch-size", type=int, default=4, help="Maximum images per batch")
        if action != "calibrate":
            p.add_argument("--axis", type=Path, help="Override the bundled direction (.npz)")
        if action == "score":
            p.add_argument("images", nargs="+", type=Path)
            continue
        data = p.add_mutually_exclusive_group(required=True)
        data.add_argument("--manifest", type=Path, help="CSV: path,group or path,mos")
        data.add_argument("--root", type=Path, help="Parent of the dataset directories")
        p.add_argument("--cache", type=Path, help="Read or create an image feature cache (.npz)")
        if action == "calibrate":
            p.add_argument("--output", type=Path, required=True, help="Direction file (.npz)")
            p.add_argument("--bundled-text", action="store_true", help="Reuse the bundled text vector")
        else:
            p.add_argument("--dataset", choices=TESTS, help="Required with --root")
            p.add_argument("--predictions", type=Path, help="Write per-image scores (.csv)")
    return parser


def _cache_key(args, paths):
    # Axes and labels do not affect the image encoder. Row order does.
    h = hashlib.sha256()
    version = "sc2-five-448-fp16-v2" if args.fp16 else "sc2-five-448-v1"
    settings = [version, args.model, args.fp16, str(args.device)]
    if args.weights:
        settings.append(str(args.weights.resolve()))
    h.update(json.dumps(settings).encode())
    for path in paths:
        stat = path.stat()
        h.update(json.dumps([str(path.resolve()), stat.st_size, stat.st_mtime_ns]).encode())
    return h.hexdigest()


def _extract(args, paths, encoder):
    cache = getattr(args, "cache", None)
    if cache:
        key = _cache_key(args, paths)
        if cache.exists():
            with np.load(cache, allow_pickle=False) as data:
                if "key" not in data or data["key"].item() != key:
                    raise ValueError("Incompatible feature cache. Choose a fresh --cache path.")
                x = data["features"]
            if args.fp16 and x.dtype != np.float16:
                raise ValueError("Expected an FP16 feature cache")
            if x.ndim != 2 or len(x) != len(paths) or not np.isfinite(x).all():
                raise ValueError("Incomplete feature cache")
            return x
    model = encoder()
    batches = []
    for i in range(0, len(paths), args.batch_size):
        images = []
        for path in paths[i:i + args.batch_size]:
            with Image.open(path) as im:
                images.append(im.convert("RGB"))
        batches.append(model.images(images, batch_size=args.batch_size))
        if len(paths) > 32 and (len(batches) == 1 or len(batches) % 25 == 0):
            print(f"{i + len(images)}/{len(paths)} images", file=sys.stderr)
    x = np.vstack(batches)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with cache.open("xb") as f:
            np.savez(f, key=key, features=x)
    return x


def _metrics(y, scores):
    from scipy.stats import spearmanr, pearsonr

    # Accumulate statistics in double precision after the scores are final.
    scores = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores).all() or not np.ptp(scores):
        raise ValueError("Correlation requires finite, nonconstant predictions")
    return {"srcc": float(spearmanr(y, scores).statistic),
            "plcc": float(pearsonr(y, scores).statistic)}


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        args.device, args.fp16 = inference_settings(args.model, args.device, args.fp16)
    except ValueError as exc:
        parser.error(str(exc))
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.action == "evaluate" and bool(args.root) != bool(args.dataset):
        parser.error("Use --root with --dataset, or --manifest alone")
    for key, suffix in [("output", ".npz"), ("cache", ".npz"), ("predictions", ".csv")]:
        path = getattr(args, key, None)
        if path and path.suffix != suffix:
            parser.error(f"--{key} requires a {suffix} filename")
    write_to = getattr(args, "output", None) or getattr(args, "predictions", None)
    if write_to and write_to.exists():
        parser.error(f"Output already exists: {write_to}. Choose a new filename.")
    if write_to and args.cache and write_to.resolve() == args.cache.resolve():
        parser.error("Use separate files for output and cache")

    model = None

    def encoder():
        nonlocal model
        if model is None:
            model = Encoder(args.model, device=args.device, weights=args.weights, fp16=args.fp16)
        return model

    source = args.action == "calibrate"
    if args.action == "score":
        paths = args.images
    elif args.manifest:
        paths, labels = manifest(args.manifest, source=source)
    else:
        paths, labels = native("tid2013" if source else args.dataset, args.root)

    if source:
        text = Direction.load(args.model).t if args.bundled_text else encoder().text()
        features = _extract(args, paths, encoder)
        axis = calibrate(features, labels, text)
        axis.save(args.output, args.model)
        print(json.dumps({"model": args.model, "images": len(paths), "groups": len(set(labels)),
                          "output": str(args.output), "correction_norm": float(np.linalg.norm(axis.m))}))
        return

    axis = Direction.load(args.model, args.axis)
    features = _extract(args, paths, encoder)
    initial, scores = axis.score(features, initial=True), axis.score(features)
    if args.action == "score":
        for path, before, after in zip(paths, initial, scores):
            print(json.dumps({"path": str(path), "initial": float(before), "sc2": float(after)}))
        return

    result = {"model": args.model, "dataset": args.dataset or args.manifest.stem,
              "n": len(paths), "initial": _metrics(labels, initial), "sc2": _metrics(labels, scores)}
    if args.predictions:
        args.predictions.parent.mkdir(parents=True, exist_ok=True)
        with args.predictions.open("x", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["path", "mos", "initial", "sc2"])
            writer.writerows(zip(paths, labels, map(float, initial), map(float, scores)))
    print(json.dumps(result))
