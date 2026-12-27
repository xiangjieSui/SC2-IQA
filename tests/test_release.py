"""Check that the public summary is derived from the per-dataset numbers."""
import csv
import re
import tomllib
from pathlib import Path

import numpy as np

from sc2iqa.benchmarks import TESTS
from sc2iqa.encoders import MODELS

ROOT = Path(__file__).resolve().parents[1]


def test_benchmark_table():
    with (ROOT / "results/iqa.csv").open(newline="", encoding="utf-8") as file:
        records = list(csv.DictReader(file))
    assert len(records) == len(MODELS) * len(TESTS)
    for r in records:
        assert int(r["n"]) == TESTS[r["dataset"]]
    metrics = ["initial_srcc", "sc2_srcc", "initial_plcc", "sc2_plcc"]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    values = []
    for model in MODELS:
        rows = [r for r in records if r["model"] == model]
        assert {r["dataset"] for r in rows} == set(TESTS)
        x = np.array([[float(r[k]) for k in metrics] for r in rows])
        values.append(x)
        a, b, c, d = x.mean(0)
        assert f"| `{model}` | {a:.3f} | **{b:.3f}** | {c:.3f} | **{d:.3f}** |" in readme
    all_scores = np.vstack(values)
    a, b, c, d = all_scores.mean(0)
    assert f"| **Mean** | {a:.3f} | **{b:.3f}** | {c:.3f} | **{d:.3f}** |" in readme
    assert (all_scores[:, 1] > all_scores[:, 0]).sum() == 36
    assert (all_scores[:, 3] > all_scores[:, 2]).sum() == 37


def test_paper_transfer_prompts():
    from examples.transfer import prompts

    assert len(prompts("CountBench", "number")) == 16
    assert len(prompts("Transient Attributes", "winter")) == 4
    assert len(prompts("FSC147", "number")) == 16


def test_local_documentation_links():
    for doc in [ROOT / "README.md", ROOT / "docs/reproduction.md"]:
        for target in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
            if target.startswith(("https://", "http://", "#")):
                continue
            path = (doc.parent / target.split("#", 1)[0]).resolve()
            assert path.is_relative_to(ROOT) and path.exists(), target


def test_release_metadata():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert project["license"] == "MIT" and "license: MIT" in citation
    assert (ROOT / "LICENSE").read_text(encoding="utf-8").startswith("MIT License")
    assert project["urls"]["Repository"] in citation
    assert f'version: "{project["version"]}"' in citation
