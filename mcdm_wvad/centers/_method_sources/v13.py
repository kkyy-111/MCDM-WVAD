"""Selected normal-reference training definitions."""

def add_source_statistics(stats, names, mask, candidates, weights):
    """首 30 批按来源累积两路原始软分配的一、二阶矩。"""
    if not names or mask.numel() % len(names):
        raise RuntimeError('批次特征无法按视频文件映射')
    counts = mask.reshape(len(names), -1).sum(1).tolist()
    if sum(counts) != len(candidates):
        raise RuntimeError('首 30 批候选数量不守恒')
    offset = 0
    for name, count in zip(names, counts):
        src = source_id(name)
        if count:
            x, w = candidates[offset:offset+count], weights[offset:offset+count]
            if src not in stats:
                stats[src] = {
                    'sum': torch.zeros((2, x.shape[-1]), device=x.device, dtype=x.dtype),
                    'sum_sq': torch.zeros((2, x.shape[-1]), device=x.device, dtype=x.dtype),
                    'mass': torch.zeros(2, device=x.device, dtype=x.dtype),
                    'count': 0,
                }
            row = stats[src]
            row['sum'].add_(w.T @ x)
            row['sum_sq'].add_(w.T @ x.square())
            row['mass'].add_(w.sum(0))
            row['count'] += int(count)
        offset += count


def make_bank(stats, variance, eps):
    """只有训练正常来源；用留一来源近邻和来源内离散度定支持尺度。"""
    names = sorted(stats)
    if len(names) < 30:
        raise RuntimeError('首 30 批训练正常来源不足')
    centers = torch.stack([
        stats[s]['sum'] / stats[s]['mass'][:, None].clamp_min(eps)
        for s in names
    ])  # [source, prototype, channel]
    if not torch.isfinite(centers).all():
        raise RuntimeError('跨来源支持库中有非有限中心')
    radius = []
    whitened = centers / variance.sqrt()[None, None, :]
    for k in range(2):
        # 每个来源只与其他来源比较；二阶矩反映候选在该来源内部的散度。
        d = torch.cdist(whitened[:, k], whitened[:, k])
        d.fill_diagonal_(float('inf'))
        nearest = d.min(1).values
        within = torch.stack([
            (((stats[s]['sum_sq'][k] / stats[s]['mass'][k].clamp_min(eps)
                - centers[i, k].square()).clamp_min(0)) / variance).sum()
            for i, s in enumerate(names)
        ])
        typical = torch.sqrt(nearest.square() + within)
        r = typical.median()
        if not bool(torch.isfinite(r)) or r.item() <= eps:
            raise RuntimeError('训练正常来源无法确定正的支持尺度')
        radius.append(r)
    return {'names': names, 'index': {s: i for i, s in enumerate(names)},
            'centers': whitened, 'radius': torch.stack(radius)}


def source_indices(names, mask, bank):
    """严格遵守 flat[mask] 的文件、片段顺序，未入库来源记作 -1。"""
    counts = mask.reshape(len(names), -1).sum(1).tolist()
    indices = []
    for name, count in zip(names, counts):
        indices.extend([bank['index'].get(source_id(name), -1)] * int(count))
    if len(indices) != int(mask.sum().item()):
        raise RuntimeError('候选与来源索引不一致')
    return torch.tensor(indices, device=mask.device, dtype=torch.long)


def support_weights(candidates, source_index, bank, variance):
    """留自身来源之外的最近正常来源支持，浮点权重范围 [0,1]。"""
    if candidates.shape[0] != source_index.numel():
        raise RuntimeError('来源映射与候选数量不一致')
    x = candidates / variance.sqrt()[None, :]
    good = source_index >= 0
    row = torch.arange(len(candidates), device=candidates.device)[good]
    support = []
    nearest_list = []
    for k in range(2):
        d = torch.cdist(x, bank['centers'][:, k])
        d[row, source_index[good]] = float('inf')
        nearest = d.min(1).values
        s = torch.exp(-.5 * (nearest / bank['radius'][k]).square())
        support.append(s)
        nearest_list.append(nearest)
    out = torch.stack(support, dim=1)
    if not torch.isfinite(out).all() or not bool((out >= 0).all()):
        raise RuntimeError('训练正常支持权重非法')
    return out, torch.stack(nearest_list, dim=1)


def install_pair(memory, context):
    original = memory.update_aux

    def wrapped(normal_features, core_mean, shared_variance):
        step = context['step']
        flat, _ = memory._flatten_features(normal_features.detach())
        core, var = memory._prepare_bn_statistics(core_mean, shared_variance, flat)
        d0 = torch.sqrt((((flat - core).square() / var).sum(-1)).clamp_min(0))
        threshold = torch.quantile(d0, memory.edge_quantile)
        mask = d0 >= threshold
        candidates = flat[mask]
        if candidates.numel() == 0:
            raise RuntimeError(f'第 {step} 批 q70 候选为空')

        if step == 1:
            memory._initialize_missing_aux(candidates, core, var)
            if not bool(memory.aux_initialized.all()):
                raise RuntimeError('第一批双 AUX 未初始化')
        before = memory.aux_centers.detach().clone()
        dynamic_weight, dynamic_mass, dynamic_target = route(
            candidates, before, var, memory.route_temperature, memory.eps)
        if step <= 30:
            add_source_statistics(context['stats'], context['names'], mask,
                                  candidates, dynamic_weight)
        else:
            reference = context['reference']
            route_weight, mass, target = route(
                candidates, reference, var, memory.route_temperature, memory.eps)
            for k in range(2):
                if mass[k].item() >= memory.min_route_mass:
                    context['shadow']['reference_only'][k].mul_(memory.momentum).add_(
                        target[k], alpha=1-memory.momentum)
            index = source_indices(context['names'], mask, context['bank'])
            support, nearest = support_weights(candidates, index, context['bank'], var)
            weighted = route_weight * support
            weighted_mass = weighted.sum(0)
            weighted_target = weighted.T @ candidates / weighted_mass[:, None].clamp_min(memory.eps)
            for k in range(2):
                if weighted_mass[k].item() >= memory.min_route_mass:
                    context['shadow']['support_weighted'][k].mul_(memory.momentum).add_(
                        weighted_target[k], alpha=1-memory.momentum)
            if step in STEPS:
                context['target_diagnostics'] = {
                    'unweighted_mass': mass.tolist(),
                    'support_weighted_mass': weighted_mass.tolist(),
                    'weighted_mean_support': (weighted_mass / mass.clamp_min(memory.eps)).tolist(),
                    'nearest_distance_median': nearest.median(0).values.tolist(),
                    'unweighted_target_distance': distance_between(target, var),
                    'weighted_target_distance': distance_between(weighted_target, var),
                }
        log = original(normal_features=normal_features, core_mean=core_mean,
                       shared_variance=shared_variance)
        expected = before.clone()
        for k in range(2):
            if dynamic_mass[k].item() >= memory.min_route_mass:
                expected[k].mul_(memory.momentum).add_(
                    dynamic_target[k], alpha=1-memory.momentum)
        if (int(log['num_candidates']) != len(candidates)
                or not torch.allclose(log['threshold'], threshold, rtol=0, atol=.003)
                or not torch.allclose(log['route_mass'], dynamic_mass, rtol=1e-4, atol=.05)
                or not torch.allclose(memory.aux_centers, expected, rtol=1e-5, atol=1e-5)):
            raise RuntimeError(f'第 {step} 批原始路径与复算不一致')
        if step == 30:
            context['reference'] = source_reference(context['stats'], memory.eps)
            context['bank'] = make_bank(context['stats'], var, memory.eps)
            context['bank_radius'] = context['bank']['radius'].tolist()
            context['bank_sources'] = len(context['bank']['names'])
            context['shadow'] = {
                name: memory.aux_centers.detach().clone()
                for name in ('reference_only', 'support_weighted')
            }
            context['stats'].clear()  # 不保留训练特征或每来源累积状态。
        return log

    memory.update_aux = wrapped
