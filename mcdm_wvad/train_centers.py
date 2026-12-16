"""Calibrate and fit auxiliary normal references using training caches."""
import argparse
import os
from pathlib import Path
from types import SimpleNamespace

from .common import read, require, sha


def training_identity(data, manifest, statistics, config_path):
    paths = list(dict.fromkeys(row[key] for row in data for key in ("path", "calibration_path") if row.get(key)))
    return {"config_sha256": sha(config_path), "manifest_sha256": sha(manifest),
            "bn_statistics_sha256": sha(statistics), "training_bundles_sha256": [sha(path) for path in paths]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "fit"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--statistics", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    # Match the reference runner's BLAS settings before importing NumPy.
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    if args.stage == "calibrate":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
    from .centers import prototypes
    from .centers.legacy_runtime import load_math
    from .core_v53 import load_arrays

    config = read(args.config)
    data = read(args.manifest)
    for row in data:
        require(row["split"] == "train" and row["label"] in (0, 1)
                and bool(row["normal"]) == (row["label"] == 0), "Expected weakly labeled training videos")
        for key in ("path", "calibration_path"):
            if row.get(key):
                row[key] = str(args.manifest.parent / row[key])
    identity = training_identity(data, args.manifest, args.statistics, args.config)
    args.output.mkdir(parents=True, exist_ok=True)
    stats = load_arrays(args.statistics)
    means = [stats[f"mean{i}"].astype(float) for i in (1, 2)]
    variances = [stats[f"var{i}"].astype(float) for i in (1, 2)]
    crops = config["crops"]
    group = (lambda name: name.split("__#", 1)[0].casefold()) if crops == 5 else None
    math = load_math(with_initializer=args.stage == "calibrate", crops=crops, source_group=group)
    prototypes.PROTOTYPE_CONFIG.update(calibration_seed=config["calibration_seed"], fit_seed=config["prototype_seed"],
                                       available_group_unit="parent video" if crops == 5 else "video ID")
    for name in ("c", "v", "d", "q", "u"):
        settings = getattr(getattr(math, name), "CONFIG", {})
        if "seed" in settings:
            settings["seed"] = config["prototype_seed"]

    if args.stage == "calibrate":
        from .method import configure_runtime
        configure_runtime()
        bn = [SimpleNamespace(running_mean=torch.as_tensor(stats[f"mean{i}"].copy(), device=args.device),
                              running_var=torch.as_tensor(stats[f"var{i}"].copy(), device=args.device))
              for i in (1, 2)]
        # The calibration routine reads only the supplied frozen BN buffers.
        teacher = SimpleNamespace(normal_head=SimpleNamespace(bns=bn), state_dict=dict)
        prototypes.calibrate(data, teacher, args.output, identity, math, args.device, crops=crops)
    else:
        require(prototypes.stage_done(args.output, "prototype_calibration", prototypes.digest(identity)),
                "Calibrate this configuration and training manifest before fitting")
        with load_arrays(args.output / "initial_prototypes_v59.json") as initial:
            prototypes.fit_prototypes(SimpleNamespace(out=args.output), data, means, variances,
                                      identity, [initial["z1"].copy(), initial["z2"].copy()], maths=math)


if __name__ == "__main__":
    main()
