"""UR-DMU-inspired discriminative transfer, NOT a full UR-DMU reproduction.

Official code definitions: sigmoid dot-product memories, slot-top-k read,
four memory BCE terms (including top-k(1-N(A))), normalized triplet margin=1.
Adaptations: frozen h512, train-normal standardization, learned D=128
projection, deterministic bounded log-odds residual, no NUL or reconstruction.
"""
import copy
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .common import check


def odds_update(probability, shift):
    """sigmoid(logit(p)+shift), including p=0/1, exactly identity at shift=0.

    p' = p + p(1-p)expm1(shift)/(1+p*expm1(shift)). No logit clamp.
    """
    change = torch.expm1(shift)
    return probability + probability*(1-probability)*change/(1+probability*change)


def top_temporal(values, valid):
    """Crop mean FIRST, then valid temporal top floor(T/16)+1, per video."""
    check(values.ndim == 3 and valid.shape == (values.shape[0], values.shape[2]), 'invalid temporal mask')
    sequence = values.mean(1)
    result = []
    for v, mask in zip(sequence, valid):
        v = v[mask]
        check(v.numel() > 0, 'empty temporal bag')
        result.append(v.topk(min(v.numel(), v.numel()//16+1)).values.mean())
    return torch.stack(result)


def memory_loss(n_response, a_response, valid, labels):
    """Matches official train.py, not the differing paper Eq.(5) weak-N term."""
    terms = {key: [] for key in ('N_on_N', 'A_on_N', 'A_on_A_top', 'reject_N_on_A_top')}
    for i, label in enumerate(labels.detach().tolist()):
        n = n_response[i].mean(0)[valid[i]]
        a = a_response[i].mean(0)[valid[i]]
        check(n.numel() > 0 and label in (0, 1), 'invalid memory labels')
        if label == 0:
            terms['N_on_N'].append(F.binary_cross_entropy(n, torch.ones_like(n)))
            terms['A_on_N'].append(F.binary_cross_entropy(a, torch.zeros_like(a)))
        else:
            k = min(n.numel(), n.numel()//16+1)
            aa = a.topk(k).values.mean()
            reject = (1-n).topk(k).values.mean()
            terms['A_on_A_top'].append(F.binary_cross_entropy(aa, torch.ones_like(aa)))
            terms['reject_N_on_A_top'].append(F.binary_cross_entropy(reject, torch.ones_like(reject)))
    check(all(terms.values()), 'memory loss requires normal AND weak-abnormal videos')
    values = {key: torch.stack(v).mean() for key, v in terms.items()}
    return sum(values.values()), values


def selected_feature(z, response, valid):
    """Official selection per crop, then crop average; padding excluded."""
    result = []
    for feature, score, mask in zip(z, response, valid):
        length = int(mask.sum())
        check(length > 0, 'empty triplet video')
        k = min(length, length//16+1)
        score = score.masked_fill(~mask[None], -torch.inf)
        ids = score.topk(k, dim=-1).indices
        selected = feature.gather(1, ids[..., None].expand(-1, -1, feature.shape[-1]))
        result.append(selected.mean((0, 1)))
    return torch.stack(result)


def triplet_loss(z, n_response, a_response, valid, labels):
    normals = labels == 0
    abnormal = labels == 1
    check(int(normals.sum()) == int(abnormal.sum()) > 0, 'triplet requires equal paired classes')
    anchor = selected_feature(z[normals], n_response[normals], valid[normals])
    positive = selected_feature(z[abnormal], n_response[abnormal], valid[abnormal])
    negative = selected_feature(z[abnormal], a_response[abnormal], valid[abnormal])
    return F.triplet_margin_loss(F.normalize(anchor, dim=-1, eps=1e-8),
        F.normalize(positive, dim=-1, eps=1e-8), F.normalize(negative, dim=-1, eps=1e-8), margin=1., p=2)


class MemoryUnit(nn.Module):
    def __init__(self, dim=128, slots=60):
        super().__init__()
        self.dim, self.slots = dim, slots
        self.bank = nn.Parameter(torch.empty(slots, dim))
        nn.init.uniform_(self.bank, -1/math.sqrt(dim), 1/math.sqrt(dim))

    def forward(self, z):
        weights = torch.sigmoid(z @ self.bank.t()/math.sqrt(self.dim))
        response = weights.topk(self.slots//16+1, dim=-1).values.mean(-1)
        return response, weights @ self.bank


class TransferDetector(nn.Module):
    def __init__(self, original_head, mean, scale, use_memory, dim=128, slots=60, logit_bound=.5, crops=10):
        super().__init__()
        self.crops = crops
        self.use_memory, self.logit_bound = bool(use_memory), float(logit_bound)
        self.register_buffer('mean', torch.as_tensor(mean, dtype=torch.float32).clone())
        self.register_buffer('scale', torch.as_tensor(scale, dtype=torch.float32).clone())
        check(self.mean.shape == self.scale.shape == (512,) and bool((self.scale > 0).all()), 'invalid normalization')
        self.head = copy.deepcopy(original_head).eval().requires_grad_(False)
        self.projection = nn.Sequential(nn.Linear(512, dim), nn.GELU(), nn.Linear(dim, dim), nn.LayerNorm(dim))
        self.correction = nn.Sequential(nn.Linear(2*dim, 64), nn.ReLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)
        # Banks are initialized AFTER all shared layers, preserving matched starts.
        if self.use_memory:
            self.normal_memory = MemoryUnit(dim, slots)
            self.anomaly_memory = MemoryUnit(dim, slots)
        self.dim = dim

    def train(self, mode=True):
        super().train(mode)
        self.head.eval()
        return self

    def forward(self, x, ablate_memory=False):
        check(x.ndim == 4 and x.shape[1] == self.crops and x.shape[-1] == 512, 'expected [batch,crops,segments,512]')
        x = x.detach()  # the historical feature path never receives gradients
        b, c, t, d = x.shape
        with torch.no_grad():
            base = self.head(x.reshape(b*c, t, d).transpose(1, 2))[-1].reshape(b, c, t)
        z = self.projection((x-self.mean)/self.scale)
        z = F.normalize(z, dim=-1, eps=1e-8)*math.sqrt(self.dim)
        result = {'z': z, 'base': base}
        if self.use_memory:
            nr, nv = self.normal_memory(z)
            ar, av = self.anomaly_memory(z)
            extra = nv+av
            result.update(n_response=nr, a_response=ar, n_read=nv, a_read=av)
            if ablate_memory:
                extra = torch.zeros_like(extra)
        else:
            extra = torch.zeros_like(z)
        shift = self.logit_bound*torch.tanh(self.correction(torch.cat((z, extra), dim=-1)).squeeze(-1))
        result['shift'] = shift
        result['probability'] = odds_update(base, shift)
        return result


def train_normal_statistics(rows, variance_floor_fraction=.01):
    """TRAIN known normals only; each source, video, crop and token balanced."""
    selected = [r for r in rows if r['split'] == 'train' and r['label'] == 0]
    check(bool(selected), 'no known-normal training videos')
    groups = {}
    for r in selected: groups.setdefault(r['source'], []).append(r)
    mean = np.zeros(512, dtype=np.float64)
    for group in groups.values():
        for r in group: mean += r['h'].astype(np.float64).mean((0, 1))/(len(groups)*len(group))
    variance = np.zeros_like(mean)
    for group in groups.values():
        for r in group: variance += np.square(r['h'].astype(np.float64)-mean).mean((0, 1))/(len(groups)*len(group))
    positive = variance[variance > 0]
    floor = max(1e-6, float(np.median(positive))*variance_floor_fraction if len(positive) else 1e-6)
    scale = np.sqrt(np.maximum(variance, floor))
    check(np.isfinite(mean).all() and np.isfinite(scale).all(), 'nonfinite normal statistics')
    return mean.astype(np.float32), scale.astype(np.float32), {'normal_training_videos': len(selected),
        'normal_training_sources': len(groups), 'variance_floor': floor,
        'floored_dimensions': int((variance < floor).sum()), 'development_used': False, 'weak_A_used': False,
        'source_video_crop_token_balanced': True}
