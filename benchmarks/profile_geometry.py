#!/usr/bin/env python3
"""Measure complete URDF geometry postprocessing on perturbed UR10 definitions.

Run the same driver with another checkout on PYTHONPATH to compare revisions.
The perturbations exercise geometry processing, not physical calibration accuracy.
"""

import argparse
import hashlib
import json
import os
import platform
import statistics
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import scipy

from kinematic_calib import geometry_postprocess
from kinematic_calibration.experiment import example_urdf

MODES = {
    "default": {},
    "svd": {"enable_svd_gauge_allocation": True},
    "nominal": {"enable_nominal_allocation": True},
    "anchored": {"enable_nominal_allocation": True, "anchor_joint": "Joint1"},
}


def inputs(path, samples, seed):
    rng = np.random.default_rng(seed)
    definitions = []
    for joint in ET.parse(path).getroot().findall("joint"):
        parent = joint.find("parent").get("link")
        child = joint.find("child").get("link")
        origin = joint.find("origin")
        item = {"name": f"{parent}-{child}"}
        for field, sigma in (("xyz", 0.001), ("rpy", 0.002)):
            nominal = np.fromstring(origin.get(field), sep=" ")
            item[field] = (nominal + rng.normal(0, sigma, 3)).tolist()
        definitions.append(item)
    return definitions, path, rng.uniform(-2, 2, (samples, 6))


def digest(result):
    return hashlib.sha256(
        json.dumps(result, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def measure(path, samples, seed, mode, repeats):
    args = inputs(path, samples, seed)
    options = MODES[mode]
    postprocess = geometry_postprocess.postprocess_urdf_definitions
    warmup = postprocess(*args, **options)
    fingerprint = digest(warmup)
    report = warmup[1]
    assert report["equivalence_verification"]["total_samples"] == samples + 2048
    runs = []
    for _ in range(repeats):
        wall, cpu = time.perf_counter(), time.process_time()
        result = postprocess(*args, **options)
        wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
        assert digest(result) == fingerprint
        runs.append({"wall_seconds": wall, "cpu_seconds": cpu})
    return {
        "samples": samples,
        "mode": mode,
        "selected": report["selected_parameter_source"],
        "result_sha256": fingerprint,
        "median_cpu_seconds": statistics.median(row["cpu_seconds"] for row in runs),
        "median_wall_seconds": statistics.median(row["wall_seconds"] for row in runs),
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, nargs="+", default=[100, 1000])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=["default", "svd"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, default=Path("/tmp/geometry-profile.json")
    )
    args = parser.parse_args()
    if min(*args.samples, args.repeats) <= 0 or args.seed < 0:
        parser.error("counts must be positive and seed must be non-negative")
    path = example_urdf()
    report = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "seed": args.seed,
        "threads": {
            key: os.environ.get(key)
            for key in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        },
        "sha256": {
            source.name: hashlib.sha256(source.read_bytes()).hexdigest()
            for source in (path, Path(__file__), Path(geometry_postprocess.__file__))
        },
        "cases": [],
    }
    for mode in args.modes:
        for samples in args.samples:
            case = measure(path, samples, args.seed, mode, args.repeats)
            report["cases"].append(case)
            print(json.dumps(case), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
