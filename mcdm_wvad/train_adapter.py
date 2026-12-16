"""Train a full or control adapter from frozen training contexts."""
import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch.nn import functional as F
import numpy as np

from .common import read, require
from .core_v53 import load_arrays, state_snapshot, verify_state
from .dual_memory import memory_loss, top_temporal, train_normal_statistics, triplet_loss
from .method import build_adapter, build_detector, configure_runtime


def batch_schedule(rows, config):
    by_label = [{}, {}]
    for index, row in enumerate(rows):
        by_label[row["label"]].setdefault(row["source"], []).append(index)
    require(all(by_label), "Adapter training requires both video classes")
    rng = np.random.default_rng(config["adapter_batch_seed"])
    for _ in range(config["adapter_steps"]):
        batch = []
        for groups in by_label:
            if config["crops"] == 10:
                indices = [i for group in groups.values() for i in group]
                batch.extend(rng.choice(indices, 4, replace=len(indices) < 4))
            else:
                sources = sorted(groups)
                selected = rng.choice(len(sources), 4, replace=len(sources) < 4)
                batch.extend(rng.choice(groups[sources[i]]) for i in selected)
        yield batch


def pack(rows, device):
    size = max(row["h"].shape[1] for row in rows)
    crops = rows[0]["h"].shape[0]
    h = torch.zeros(len(rows), crops, size, 512, device=device)
    valid = torch.zeros(len(rows), size, dtype=torch.bool, device=device)
    for i, row in enumerate(rows):
        length = row["h"].shape[1]
        h[i, :, :length] = torch.from_numpy(row["h"]).to(device)
        valid[i, :length] = True
    return h, valid, torch.tensor([row["label"] for row in rows], device=device)


def load_training_rows(manifest):
    rows = []
    for entry in read(manifest):
        require(entry["split"] == "train" and entry["label"] in (0, 1), "Expected weakly labeled training videos")
        with load_arrays(manifest.parent / entry["path"], keys=("h512",)) as values:
            h = values["h512"].copy()
        require(h.ndim == 3 and h.dtype == np.float32 and h.shape[-1] == 512 and h.shape[1] > 0,
                "Expected float32 contexts [crops, segments, 512]")
        rows.append(dict(entry, h=h))
    return rows


def train(rows, head, config, arm, device):
    require(all(row["h"].shape[0] == config["crops"] for row in rows), "Training crop count differs from config")
    mean, scale, _ = train_normal_statistics(rows)
    torch.manual_seed(config["adapter_seed"])
    if arm == "mlp" and config["crops"] == 10:
        # ShanghaiTech initializes the full model before the capacity-matched control.
        full = build_adapter(head, mean, scale, config, "dual_memory")
        model = build_adapter(head, mean, scale, config, arm)
        shared = {k: v for k, v in full.state_dict().items() if "memory." not in k}
        model.load_state_dict(shared, strict=False)
    else:
        model = build_adapter(head, mean, scale, config, arm)
    model = model.to(device).train()
    frozen = state_snapshot(model.head)
    parameters = [value for value in model.parameters() if value.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=1e-4, weight_decay=0.)
    for step, indices in enumerate(batch_schedule(rows, config), 1):
        h, valid, labels = pack([rows[i] for i in indices], device)
        optimizer.zero_grad(set_to_none=True)
        result = model(h)
        pooled = top_temporal(result["probability"], valid)
        loss = F.binary_cross_entropy(pooled.clamp(1e-7, 1-1e-7), labels.float())
        if arm == "dual_memory":
            n, a = result["n_response"], result["a_response"]
            memory, _ = memory_loss(n, a, valid, labels)
            loss = loss + .1 * memory + .1 * triplet_loss(result["z"], n, a, valid, labels)
        require(bool(torch.isfinite(loss)), "Nonfinite adapter loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 5., error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 25 == 0:
            print(f"step={step} loss={loss.detach().item():.7f}", flush=True)
    verify_state(model.head, frozen, "Detector head")
    return {key: value.detach().cpu() for key, value in model.state_dict().items() if not key.startswith("head.")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--detector-source", required=True, type=Path)
    parser.add_argument("--detector-module", default="models.model")
    parser.add_argument("--detector", required=True)
    parser.add_argument("--arm", choices=("dual_memory", "mlp", "mil_only_dual_memory"), default="dual_memory")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    configure_runtime()
    config = read(args.config)
    import importlib
    sys.path.insert(0, str(args.detector_source.resolve()))
    model_class = importlib.import_module(args.detector_module).WSAD
    detector = build_detector(model_class, config, args.detector, args.device)
    rows = load_training_rows(args.manifest)
    state = train(rows, detector.normal_head, config, args.arm, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        torch.save(state, stream)


if __name__ == "__main__":
    main()
