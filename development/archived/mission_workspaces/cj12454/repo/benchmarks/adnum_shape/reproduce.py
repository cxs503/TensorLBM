"""Run a complete clean-room CPU campaign in a new destination directory."""

import argparse
import subprocess
import tempfile
from pathlib import Path

import adapt
import campaign
import confirm_components
import continuum
import crosscheck
import extrapolate
import phase
import physical
import torch
import unbounded
from surface import fixed

HERE = Path(__file__).resolve().parent
FLAGS = "-std=c++17 -O3 -march=native -mprefer-vector-width=512 -fopenmp-simd -Wall -Wextra".split()


def build(binary):
    subprocess.run(
        ["g++", *FLAGS, HERE.parent / "adnum_transfer/sphere.cpp", "-o", binary], check=True
    )


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "sphere"
        build(exe)
        for spec in phase.cases():
            phase.run(exe, out / "phase", *spec)
    torch.set_num_threads(1)
    for fn in (
        campaign.pilot,
        campaign.confirm,
        campaign.events,
        campaign.enrichment,
        physical.run,
    ):
        fn(out)
        fixed.cache_clear()
    with (out / "continuum.jsonl").open("x") as f:
        continuum.run(f)
    for fn in (
        adapt.run,
        extrapolate.explore,
        confirm_components.run,
        confirm_components.independent,
        unbounded.run,
        crosscheck.differences,
        crosscheck.fields,
    ):
        fixed.cache_clear()
        fn(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    run(p.parse_args().out.resolve())
