"""Fit one non-IQA direction from precomputed, task-specific image features."""
import argparse
import csv

import numpy as np

from sc2iqa import calibrate
from sc2iqa.core import ASSETS
from sc2iqa.encoders import Encoder, MODELS


def prompts(dataset, attribute):
    with (ASSETS / "transfer_prompts.csv").open(encoding="utf-8", newline="") as f:
        return [(r["positive"], r["negative"]) for r in csv.DictReader(f)
                if dataset in r["dataset"].split(" / ") and r["attribute"] == attribute]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", help="NPZ containing model, source, groups and test")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--attribute", required=True)
    parser.add_argument("--weights")
    parser.add_argument("--device")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    pairs = prompts(args.dataset, args.attribute)
    if not pairs:
        parser.error("Unknown dataset/attribute. See sc2iqa/assets/transfer_prompts.csv.")
    with np.load(args.features, allow_pickle=False) as data:
        model = str(data["model"].item())
        if model not in MODELS:
            parser.error("Unrecognized model in the feature file.")
        encoder = Encoder(model, device=args.device, weights=args.weights)
        axis = calibrate(data["source"], data["groups"], encoder.text(pairs), transfer=True)
        initial = axis.score(data["test"], initial=True)
        after = axis.score(data["test"])
    with open(args.output, "xb") as f:
        np.savez_compressed(f, model=model, initial=initial, sc2=after, t=axis.t, m=axis.m)


if __name__ == "__main__":
    main()
