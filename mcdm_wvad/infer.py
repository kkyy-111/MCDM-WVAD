"""Generate frame-evaluation score bundles from precomputed RGB I3D features."""
import argparse
import importlib
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from .common import read, require


def load_features(spec, root, config, np):
    if isinstance(spec, list):
        require(len(spec) == config["crops"], "Incorrect number of crop files")
        return np.stack([np.load(root / name, allow_pickle=False) for name in spec])
    return np.load(root / spec, allow_pickle=False).transpose(1, 0, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True, type=Path, help="Ordered JSON list of video feature paths")
    parser.add_argument("--detector-source", required=True, type=Path, help="External detector repository root")
    parser.add_argument("--detector-module", default="models.model", help="Module containing WSAD")
    parser.add_argument("--detector", required=True, help="Tensor-only detector state dictionary")
    parser.add_argument("--centers", required=True, help="JSON manifest for scale1_z and scale2_z")
    parser.add_argument("--adapter", required=True, help="Full dual-memory tensor-only weights")
    parser.add_argument("--mil-only-adapter")
    parser.add_argument("--mlp-adapter")
    parser.add_argument("--output", required=True, help="Destination JSON array manifest")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    from .method import build_detector, capture, configure_runtime, bn_statistics, load_adapter, score_video, np
    from .core_v53 import load_arrays, save_npz

    config = read(args.config)
    videos = read(args.manifest)
    require(isinstance(videos, list) and videos, "Manifest must list at least one video in test order")
    sys.path.insert(0, str(args.detector_source.resolve()))
    cls = importlib.import_module(args.detector_module).WSAD
    configure_runtime()
    model = build_detector(cls, config, args.detector, args.device)
    centers = load_arrays(args.centers, keys=("scale1_z", "scale2_z"))
    stats = bn_statistics(model.normal_head)
    adapters = {"memory_multiprototype": load_adapter(model.normal_head, args.adapter, config, "dual_memory", args.device)}
    for arm, path in (("mlp", args.mlp_adapter), ("mil_only_dual_memory", args.mil_only_adapter)):
        if path:
            adapters[arm + "_refined"] = load_adapter(model.normal_head, path, config, arm, args.device)

    videos_scores = []
    for video in videos:
        geometry = capture(model, load_features(video, args.manifest.parent, config, np), args.device, config)
        values = {"B1": geometry["B1"]}
        for name, adapter in adapters.items():
            original, values[name] = score_video(geometry, stats, centers, adapter, config)
        values["multiprototype"] = original
        alpha = config["alpha"]
        values["full_fusion"] = (1.0 - alpha) * original + alpha * values["memory_multiprototype"]
        videos_scores.append(values)
    save_npz(args.output, **{key: np.concatenate([video[key] for video in videos_scores])
                              for key in videos_scores[0]})


if __name__ == "__main__":
    main()
