"""Prepare ordered test inputs or frozen training contexts from benchmark features."""
import argparse
import importlib
import os
from pathlib import Path
import sys

from .common import read, require, write


def feature_paths(root, video, crops):
    if crops == 10:
        return str(root / (video + ".npy"))
    return [str(root / f"{video}__{crop}.npy") for crop in range(crops)]


def source_group(video, crops):
    return video if crops == 10 else video.split("__#", 1)[0].casefold()


def resample(feature, np):
    bounds = np.linspace(0, len(feature), 201, dtype=np.int64)
    return np.stack([feature[lo] if lo == hi else feature[lo:hi].mean(0)
                     for lo, hi in zip(bounds[:-1], bounds[1:])]).astype(np.float32)


def prepare_training(args, config, split):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    from .method import build_detector, capture, bn_statistics, configure_runtime, np
    from .infer import load_features
    from .core_v53 import save_npz

    require(args.detector_source and args.detector, "Training requires --detector-source and --detector")
    out = args.output
    require(not out.exists() or (out.is_dir() and not any(out.iterdir())), "Select an empty training output directory")
    sys.path.insert(0, str(args.detector_source.resolve()))
    cls = importlib.import_module(args.detector_module).WSAD
    configure_runtime()
    net = build_detector(cls, config, args.detector, args.device)
    out.mkdir(parents=True, exist_ok=True)
    crops = config["crops"]
    prototype_rows = []
    adapters = {}
    for index, video in enumerate(split["train"]):
        geometry_path = f"geometry/{index:04d}.json"
        fields = {k: video[k] for k in ("id", "label")}
        fields.update(split="train", source=source_group(video["id"], crops), normal=video["label"] == 0)
        feature = load_features(feature_paths(args.features.resolve(), video["id"], crops), out, config, np)
        sampled = np.stack([resample(crop, np) for crop in feature]) if crops == 10 or fields["normal"] else None
        geometry = capture(net, sampled if crops == 10 else feature, args.device, config)
        if video["prototype"]:
            entry = dict(fields, path=geometry_path)
            if crops == 5:
                count = max(1, int(np.ceil(len(geometry["B1"]) * .1)))
                indices = np.sort(np.argsort(-geometry["B1"], kind="stable")[:count])
                selected = {name: (v[indices] if name == "B1" else v[:, indices])
                            for name, v in geometry.items() if name != "h512"}
                save_npz(out / geometry_path, original_indices=indices, **selected)
                if fields["normal"]:
                    calibration = capture(net, sampled, args.device, config)
                    entry["calibration_path"] = f"calibration/{index:04d}.json"
                    save_npz(out / entry["calibration_path"], h1=calibration["h1"], h2=calibration["h2"])
            else:
                save_npz(out / geometry_path, **{key: value for key, value in geometry.items() if key != "h512"})
            prototype_rows.append(entry)
        if video["adapter"]:
            contexts = geometry["h512"]
            if crops == 5:
                indices = np.rint(np.linspace(0, contexts.shape[1] - 1, min(contexts.shape[1], 200))).astype(np.int64)
                contexts = contexts[:, indices]
            path = f"contexts/{index:04d}.json"
            save_npz(out / path, h512=contexts)
            adapters[video["id"]] = dict(fields, path=path)
        if (index + 1) % 25 == 0:
            print(f"prepared {index + 1}/{len(split['train'])} training videos", flush=True)
    save_npz(out / "BN_statistics.json", **bn_statistics(net.normal_head))
    write(out / "prototype-train.json", prototype_rows)
    write(out / "adapter-train.json", [adapters[name] for name in split.get("adapter_order", adapters)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("test", "train"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--features", required=True, type=Path, help="Directory containing the feature NPY files")
    parser.add_argument("--output", required=True, type=Path, help="Test manifest file or training cache directory")
    parser.add_argument("--detector-source", type=Path)
    parser.add_argument("--detector-module", default="models.model")
    parser.add_argument("--detector")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    config, split = read(args.config), read(args.split)
    if args.stage == "test":
        paths = [feature_paths(args.features.resolve(), video, config["crops"]) for video in split["test"]]
        missing = [p for item in paths for p in (item if isinstance(item, list) else [item]) if not Path(p).is_file()]
        require(not missing, f"Missing {len(missing)} feature files. First missing path {missing[:1]}")
        write(args.output, paths)
    else:
        prepare_training(args, config, split)


if __name__ == "__main__":
    main()
