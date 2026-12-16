"""Selected normal-reference training definitions."""

def source_reference(stats, eps):
    if len(stats) < 30:
        raise RuntimeError('前 30 批只有少量正常训练来源，无法进行跨来源比较')
    total = next(iter(stats.values()))['sum'].new_zeros(next(iter(stats.values()))['sum'].shape)
    masses = next(iter(stats.values()))['mass'].new_zeros(2)
    for item in stats.values():
        # 同一个来源的多个视频/crop 先合并；封顶权重减少长视频主导。
        weight = item['mass'].clamp(max=SOURCE_MASS_CAP)
        total.add_(weight[:, None] * item['sum'] / item['mass'][:, None].clamp_min(eps))
        masses.add_(weight)
    return total / masses[:, None].clamp_min(eps)
