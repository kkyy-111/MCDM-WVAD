"""Inference on an ordered video of precomputed I3D crops."""
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np

from .common import require
from .dual_memory import TransferDetector, odds_update


class MLPControl(TransferDetector):
    def __init__(self, head, mean, scale, config):
        super().__init__(head, mean, scale, False, logit_bound=config["beta"], crops=config["crops"])
        name = "extra" if config["crops"] == 10 else "mlp"
        self.add_module(name, nn.Sequential(nn.Linear(128, 59), nn.ReLU(), nn.Linear(59, 128)))
        self.control_name = name

    def forward(self, x):
        x = x.detach()
        batch, crops, steps, channels = x.shape
        with torch.no_grad():
            base = self.head(x.reshape(batch*crops, steps, channels).transpose(1, 2))[-1].reshape(batch, crops, steps)
        z = F.normalize(self.projection((x-self.mean)/self.scale), dim=-1, eps=1e-8)*(128**.5)
        extra = self.get_submodule(self.control_name)(z)
        shift = self.logit_bound * torch.tanh(self.correction(torch.cat((z, extra), -1)).squeeze(-1))
        return {"base": base, "probability": odds_update(base, shift), "shift": shift, "z": z}


def build_adapter(head, mean, scale, config, arm):
    if arm == "mlp":
        return MLPControl(head, mean, scale, config)
    require(arm in {"dual_memory", "mil_only_dual_memory"}, "Unknown adapter arm")
    return TransferDetector(head, mean, scale, True, logit_bound=config["beta"], crops=config["crops"])


def load_adapter(head, path, config, arm, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = build_adapter(head, state["mean"], state["scale"], config, arm)
    model_state = model.state_dict()
    head_state = {name: value for name, value in model_state.items() if name.startswith("head.")}
    require(set(state) == model_state.keys() - head_state.keys(),
            "Expected an MCDM-WVAD adapter state with the detector head stored separately")
    model.load_state_dict({**head_state, **state}, strict=True)
    return model.to(device).eval().requires_grad_(False)


def configure_runtime():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def build_detector(model_class, config, checkpoint, device):
    options = SimpleNamespace(ratio_sample=.2, ratio_batch=.4, ratios=[16, 32], kernel_sizes=[1, 1, 1])
    net = model_class(config["input_dim"], "Train", options)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)
    net.flag = "Test"
    return net.to(device).eval().requires_grad_(False)


@torch.inference_mode()
def capture(net, features, device, config):
    """Export both classifier levels, distances, probabilities and 512-D context."""
    crops = config["crops"]
    require(features.ndim == 3 and features.shape[0] == crops and features.shape[2] == config["input_dim"],
            "Expected crop-major features [crops, segments, input_dim]")
    features = np.ascontiguousarray(features, dtype=np.float32)
    store = {}
    head_hook = net.normal_head.register_forward_hook(lambda _, inputs, result: store.update(head=result))
    context_hook = net.selfatt.register_forward_hook(lambda _, inputs, result: store.update(context=result))
    groups = [features[i:i+1] for i in range(crops)] if crops == 10 else [features]
    rows = []
    try:
        for group in groups:
            direct = net(torch.from_numpy(group).to(device))
            first, second, prob = store["head"]
            radii = [net.get_mahalanobis_distance(f, bn.running_mean, bn.running_var)
                     for f, bn in zip((first, second), net.normal_head.bns)]
            prob = prob.squeeze(1)
            torch.testing.assert_close(direct, prob * sum(radii), rtol=1e-6, atol=1e-6)
            rows.append({"a": prob.cpu().numpy(), "direct": direct.cpu().numpy(),
                         "h512": store["context"].cpu().numpy(), "h1": first.transpose(1, 2).cpu().numpy(),
                         "h2": second.transpose(1, 2).cpu().numpy(),
                         "d1": radii[0].cpu().numpy(), "d2": radii[1].cpu().numpy()})
    finally:
        head_hook.remove()
        context_hook.remove()
    result = {key: np.concatenate([row[key] for row in rows]) for key in rows[0]}
    direct = result.pop("direct")
    # The two original runners differ in the dtype used for crop averaging.
    result["B1"] = direct.mean(0, dtype=np.float64 if crops == 10 else None).astype(np.float64)
    return result


def bn_statistics(head):
    return {f"{key}{index}": getattr(bn, field).detach().cpu().numpy().copy()
            for index, bn in enumerate(head.bns, 1)
            for key, field in (("mean", "running_mean"), ("var", "running_var"))}


def apply_levelwise_score(probability, reference, gains):
    return reference - sum(np.maximum((probability * gain).mean(0) - .05 * reference, 0.) for gain in gains)


@torch.inference_mode()
def score_video(geometry, statistics, centers, adapter, config):
    original = geometry["a"].astype(np.float64)
    reference = geometry["B1"].astype(np.float64)
    gains = []
    for index in (1, 2):
        h = geometry[f"h{index}"].astype(np.float64)
        z = (h - statistics[f"mean{index}"]) / np.sqrt(np.maximum(statistics[f"var{index}"], 1e-6))
        distance = geometry[f"d{index}"].astype(np.float64)
        np.testing.assert_allclose(np.linalg.norm(z, axis=-1), distance, rtol=2e-5, atol=2e-5)
        nearest = np.linalg.norm(z[:, :, None] - centers[f"scale{index}_z"][None, None], axis=-1).min(-1)
        gains.append(distance - np.minimum(distance, nearest))
    device = adapter.mean.device
    parts = [adapter(torch.from_numpy(np.ascontiguousarray(part))[None].to(device))
             for part in np.split(geometry["h512"], range(200, original.shape[1], 200), axis=1)]
    base = np.concatenate([p["base"][0].cpu().numpy() for p in parts], axis=1).astype(np.float64)
    refined = np.concatenate([p["probability"][0].cpu().numpy() for p in parts], axis=1).astype(np.float64)
    np.testing.assert_allclose(base, original, rtol=2e-5, atol=2e-5)
    # Keep the accumulation order of each dataset's original inference runner.
    effective = np.clip(original + (refined - base) if config["crops"] == 10 else original + refined - base, 0., 1.)
    dsum = geometry["d1"].astype(np.float64) + geometry["d2"].astype(np.float64)
    refined_reference = np.maximum(reference + ((effective - original) * dsum).mean(0), 0.)
    return apply_levelwise_score(original, reference, gains), apply_levelwise_score(effective, refined_reference, gains)
