import torch
import torch.nn as nn


class BNAnchoredPrototypeMemory(nn.Module):
    """
    BN 锚定的非对称多原型记忆。

    原型定义：
        P0 = 外部 BatchNorm running_mean
        P1 ... P(K-1) = 本模块维护的 AUX 原型

    距离定义：
        所有原型统一使用 BatchNorm running_var 计算
        Mahalanobis DFM。

    重要约束：
        1. 本模块不保存 P0；
        2. 本模块不更新 P0；
        3. edge_quantile 只筛选 AUX 候选；
        4. AUX 只使用正常视频特征更新。
    """

    def __init__(
        self,
        feature_dim,
        num_prototypes=3,
        momentum=0.9,
        edge_quantile=0.70,
        route_temperature=1.0,
        min_route_mass=1.0,
        usage_momentum=0.9,
        eps=1e-6
    ):
        super().__init__()

        if int(feature_dim) < 1:
            raise ValueError(
                "feature_dim must be positive"
            )

        if int(num_prototypes) < 1:
            raise ValueError(
                "num_prototypes must be at least 1"
            )

        if not 0.0 <= float(momentum) < 1.0:
            raise ValueError(
                "momentum must satisfy 0 <= momentum < 1"
            )

        if not 0.0 <= float(edge_quantile) <= 1.0:
            raise ValueError(
                "edge_quantile must satisfy 0 <= q <= 1"
            )

        if float(route_temperature) <= 0.0:
            raise ValueError(
                "route_temperature must be positive"
            )

        self.feature_dim = int(feature_dim)
        self.num_prototypes = int(num_prototypes)

        # num_prototypes 包含一个 BN 主中心。
        self.num_aux = self.num_prototypes - 1

        # new = momentum * old
        #     + (1 - momentum) * batch_mean
        self.momentum = float(momentum)

        self.edge_quantile = float(edge_quantile)
        self.route_temperature = float(
            route_temperature
        )
        self.min_route_mass = float(min_route_mass)
        self.usage_momentum = float(usage_momentum)
        self.eps = float(eps)

        # 只保存 AUX 原型。
        # 不在这里保存 BN 主中心。
        self.register_buffer(
            "aux_centers",
            torch.zeros(
                self.num_aux,
                self.feature_dim
            )
        )

        # 标记每个 AUX 是否已经初始化。
        self.register_buffer(
            "aux_initialized",
            torch.zeros(
                self.num_aux,
                dtype=torch.bool
            )
        )

        # AUX 的软路由使用率 EMA，仅用于诊断。
        self.register_buffer(
            "aux_usage_ema",
            torch.zeros(self.num_aux)
        )

        # 实际执行 AUX 更新的次数。
        self.register_buffer(
            "num_updates",
            torch.zeros(
                (),
                dtype=torch.long
            )
        )

    def extra_repr(self):
        return (
            "feature_dim={}, "
            "num_prototypes={}, "
            "momentum={}, "
            "edge_quantile={}, "
            "route_temperature={}"
        ).format(
            self.feature_dim,
            self.num_prototypes,
            self.momentum,
            self.edge_quantile,
            self.route_temperature
        )

    def _flatten_features(self, features):
        """
        将特征转换成 [N, C]。

        支持：
            [N, C]
            [B, C, T]
            [B, T, C]

        返回：
            flat_features: [N_total, C]
            output_shape: 距离输出需要恢复的形状
        """
        if features.ndim == 2:
            if features.shape[1] != self.feature_dim:
                raise ValueError(
                    "Expected feature dimension {}, "
                    "but got shape {}".format(
                        self.feature_dim,
                        tuple(features.shape)
                    )
                )

            return features, (features.shape[0],)

        if features.ndim != 3:
            raise ValueError(
                "features must have shape "
                "[N,C], [B,C,T], or [B,T,C]"
            )

        # BN-WVAD NormalHead 输出格式：[B, C, T]
        if features.shape[1] == self.feature_dim:
            batch_size, _, num_segments = (
                features.shape
            )

            flat_features = (
                features
                .permute(0, 2, 1)
                .reshape(
                    -1,
                    self.feature_dim
                )
            )

            return (
                flat_features,
                (batch_size, num_segments)
            )

        # 兼容 [B, T, C]
        if features.shape[2] == self.feature_dim:
            batch_size, num_segments, _ = (
                features.shape
            )

            flat_features = features.reshape(
                -1,
                self.feature_dim
            )

            return (
                flat_features,
                (batch_size, num_segments)
            )

        raise ValueError(
            "Cannot find feature dimension C={} "
            "in feature shape {}".format(
                self.feature_dim,
                tuple(features.shape)
            )
        )

    def _prepare_bn_statistics(
        self,
        core_mean,
        shared_variance,
        reference
    ):
        """
        检查并整理 BN running_mean/running_var。
        """
        if core_mean.numel() != self.feature_dim:
            raise ValueError(
                "core_mean dimension does not "
                "match feature_dim"
            )

        if shared_variance.numel() != self.feature_dim:
            raise ValueError(
                "shared_variance dimension does not "
                "match feature_dim"
            )

        core_mean = (
            core_mean
            .detach()
            .reshape(self.feature_dim)
            .to(
                device=reference.device,
                dtype=reference.dtype
            )
        )

        shared_variance = (
            shared_variance
            .detach()
            .reshape(self.feature_dim)
            .to(
                device=reference.device,
                dtype=reference.dtype
            )
            .clamp_min(self.eps)
        )

        return core_mean, shared_variance

    def get_centers(self, core_mean):
        """
        动态组合全部原型。

        centers[0]：
            外部传入的 BN running_mean

        centers[1:]：
            本模块维护的 AUX 原型
        """
        core_mean = (
            core_mean
            .detach()
            .reshape(
                1,
                self.feature_dim
            )
            .to(
                device=self.aux_centers.device,
                dtype=self.aux_centers.dtype
            )
        )

        if self.num_aux == 0:
            return core_mean

        return torch.cat(
            [
                core_mean,
                self.aux_centers
            ],
            dim=0
        )

    def get_active_mask(self, device=None):
        """
        P0 永远有效。

        尚未初始化的 AUX 不参与最小距离计算。
        """
        if device is None:
            device = self.aux_initialized.device

        core_active = torch.ones(
            1,
            dtype=torch.bool,
            device=device
        )

        if self.num_aux == 0:
            return core_active

        return torch.cat(
            [
                core_active,
                self.aux_initialized.to(device)
            ],
            dim=0
        )

    def compute_core_distance(
        self,
        features,
        core_mean,
        shared_variance
    ):
        """
        计算原论文 BN-WVAD 单中心 DFM。

        d(x) = sqrt(
            sum_c(
                (x_c - BN_mean_c)^2
                / BN_var_c
            )
        )

        输入：
            features:
                [N,C]、[B,C,T] 或 [B,T,C]

        输出：
            [N] 或 [B,T]
        """
        flat_features, output_shape = (
            self._flatten_features(features)
        )

        core_mean, shared_variance = (
            self._prepare_bn_statistics(
                core_mean=core_mean,
                shared_variance=shared_variance,
                reference=flat_features
            )
        )

        difference = (
            flat_features
            - core_mean.unsqueeze(0)
        )

        squared_distance = torch.sum(
            difference.pow(2)
            / shared_variance.unsqueeze(0),
            dim=-1
        )

        distance = torch.sqrt(
            squared_distance.clamp_min(0.0)
        )

        return distance.reshape(*output_shape)

    def compute_distances(
        self,
        features,
        core_mean,
        shared_variance
    ):
        """
        计算 BN 锚定的多原型 DFM。

        对任意原型 Pk：

            d_k(x) = sqrt(
                sum_c(
                    (x_c - Pk_c)^2
                    / BN_var_c
                )
            )

        返回：
            all_distances:
                [N,K] 或 [B,T,K]

            min_distance:
                [N] 或 [B,T]

            assignment:
                [N] 或 [B,T]

            centers:
                [K,C]

            active_mask:
                [K]
        """
        flat_features, output_shape = (
            self._flatten_features(features)
        )

        core_mean, shared_variance = (
            self._prepare_bn_statistics(
                core_mean=core_mean,
                shared_variance=shared_variance,
                reference=flat_features
            )
        )

        if self.num_aux == 0:
            centers = core_mean.unsqueeze(0)
        else:
            aux_centers = self.aux_centers.to(
                device=flat_features.device,
                dtype=flat_features.dtype
            )

            centers = torch.cat(
                [
                    core_mean.unsqueeze(0),
                    aux_centers
                ],
                dim=0
            )

        # [N, K, C]
        difference = (
            flat_features.unsqueeze(1)
            - centers.unsqueeze(0)
        )

        squared_distance = torch.sum(
            difference.pow(2)
            / shared_variance.view(1, 1, -1),
            dim=-1
        )

        all_distances = torch.sqrt(
            squared_distance.clamp_min(0.0)
        )

        active_mask = self.get_active_mask(
            device=all_distances.device
        )

        # 未初始化的 AUX 不允许影响最小距离。
        all_distances = all_distances.masked_fill(
            ~active_mask.unsqueeze(0),
            float("inf")
        )

        min_distance, assignment = torch.min(
            all_distances,
            dim=-1
        )

        all_distances = all_distances.reshape(
            *output_shape,
            self.num_prototypes
        )

        min_distance = min_distance.reshape(
            *output_shape
        )

        assignment = assignment.reshape(
            *output_shape
        )

        return {
            "all_distances": all_distances,
            "min_distance": min_distance,
            "assignment": assignment,
            "centers": centers,
            "active_mask": active_mask
        }

    @torch.no_grad()
    def _initialize_missing_aux(
        self,
        candidates,
        core_mean,
        shared_variance
    ):
        """
        使用 farthest-first 初始化未初始化的 AUX。

        第一个 AUX：
            选择距离 BN 主中心最远的候选。

        后续 AUX：
            选择距离现有 AUX 最近距离最大的候选。

        这样可以降低两个 AUX 初始化到同一区域的风险。
        """
        missing_indices = torch.nonzero(
            ~self.aux_initialized,
            as_tuple=False
        ).flatten()

        if (
            missing_indices.numel() == 0
            or candidates.shape[0] == 0
        ):
            return

        available_mask = torch.ones(
            candidates.shape[0],
            dtype=torch.bool,
            device=candidates.device
        )

        for aux_index_tensor in missing_indices:
            available_indices = torch.nonzero(
                available_mask,
                as_tuple=False
            ).flatten()

            if available_indices.numel() == 0:
                break

            available_candidates = candidates[
                available_indices
            ]

            active_aux_indices = torch.nonzero(
                self.aux_initialized,
                as_tuple=False
            ).flatten()

            if active_aux_indices.numel() == 0:
                # 第一个 AUX 选择距离 CORE 最远的候选。
                difference = (
                    available_candidates
                    - core_mean.unsqueeze(0)
                )

                distance = torch.sum(
                    difference.pow(2)
                    / shared_variance.unsqueeze(0),
                    dim=-1
                )
            else:
                active_centers = self.aux_centers[
                    active_aux_indices
                ].to(
                    device=candidates.device,
                    dtype=candidates.dtype
                )

                difference = (
                    available_candidates.unsqueeze(1)
                    - active_centers.unsqueeze(0)
                )

                distance_to_active = torch.sum(
                    difference.pow(2)
                    / shared_variance.view(
                        1,
                        1,
                        -1
                    ),
                    dim=-1
                )

                # 每个候选到已有 AUX 的最近距离。
                distance = distance_to_active.min(
                    dim=1
                ).values

            selected_local_index = torch.argmax(
                distance
            )

            selected_global_index = available_indices[
                selected_local_index
            ]

            aux_index = int(
                aux_index_tensor.item()
            )

            self.aux_centers[aux_index].copy_(
                candidates[selected_global_index]
            )

            self.aux_initialized[aux_index] = True

            available_mask[
                selected_global_index
            ] = False

    @torch.no_grad()
    def update_aux(
        self,
        normal_features,
        core_mean,
        shared_variance
    ):
        """
        使用正常视频特征更新 AUX。

        更新流程：
            1. 计算所有正常特征到 BN 主中心的 DFM；
            2. 使用 edge_quantile 筛选高残差候选；
            3. 候选只在 AUX 原型之间软路由；
            4. 根据软路由加权均值更新 AUX；
            5. P0 不参与任何更新。

        注意：
            normal_features 必须只包含正常视频特征。
        """
        flat_features, _ = self._flatten_features(
            normal_features.detach()
        )

        empty_route_mass = flat_features.new_zeros(
            self.num_aux
        )

        if (
            self.num_aux == 0
            or flat_features.shape[0] == 0
        ):
            return {
                "num_normal_features": int(
                    flat_features.shape[0]
                ),
                "num_candidates": 0,
                "route_mass": empty_route_mass
            }

        core_mean, shared_variance = (
            self._prepare_bn_statistics(
                core_mean=core_mean,
                shared_variance=shared_variance,
                reference=flat_features
            )
        )

        # 到 BN 主中心的论文 DFM。
        difference_to_core = (
            flat_features
            - core_mean.unsqueeze(0)
        )

        core_distance = torch.sqrt(
            torch.sum(
                difference_to_core.pow(2)
                / shared_variance.unsqueeze(0),
                dim=-1
            ).clamp_min(0.0)
        )

        # edge_quantile 只负责筛选 AUX 候选。
        threshold = torch.quantile(
            core_distance,
            self.edge_quantile
        )

        candidate_mask = (
            core_distance >= threshold
        )

        candidates = flat_features[
            candidate_mask
        ]

        if candidates.shape[0] == 0:
            return {
                "num_normal_features": int(
                    flat_features.shape[0]
                ),
                "num_candidates": 0,
                "threshold": threshold,
                "route_mass": empty_route_mass
            }

        # 初始化未初始化的 AUX。
        self._initialize_missing_aux(
            candidates=candidates,
            core_mean=core_mean,
            shared_variance=shared_variance
        )

        active_aux_indices = torch.nonzero(
            self.aux_initialized,
            as_tuple=False
        ).flatten()

        if active_aux_indices.numel() == 0:
            return {
                "num_normal_features": int(
                    flat_features.shape[0]
                ),
                "num_candidates": int(
                    candidates.shape[0]
                ),
                "threshold": threshold,
                "route_mass": empty_route_mass
            }

        active_centers = self.aux_centers[
            active_aux_indices
        ].to(
            device=candidates.device,
            dtype=candidates.dtype
        )

        # [num_candidates, num_active_aux, C]
        difference_to_aux = (
            candidates.unsqueeze(1)
            - active_centers.unsqueeze(0)
        )

        route_distance = torch.sqrt(
            torch.sum(
                difference_to_aux.pow(2)
                / shared_variance.view(
                    1,
                    1,
                    -1
                ),
                dim=-1
            ).clamp_min(0.0)
        )

        # 候选只在 AUX 之间竞争。
        route_weight = torch.softmax(
            -route_distance
            / self.route_temperature,
            dim=-1
        )

        # 每个 AUX 获得的有效质量。
        route_mass = route_weight.sum(dim=0)

        # 每个 AUX 的加权 batch 均值。
        weighted_sum = (
            route_weight.transpose(0, 1)
            @ candidates
        )

        batch_centers = (
            weighted_sum
            / route_mass.unsqueeze(1).clamp_min(
                self.eps
            )
        )

        # AUX EMA 更新。
        for (
            local_index,
            aux_index_tensor
        ) in enumerate(active_aux_indices):
            if (
                route_mass[local_index].item()
                < self.min_route_mass
            ):
                continue

            aux_index = int(
                aux_index_tensor.item()
            )

            self.aux_centers[aux_index].mul_(
                self.momentum
            ).add_(
                batch_centers[local_index],
                alpha=1.0 - self.momentum
            )

        # 保存完整的 AUX route mass。
        route_mass_full = flat_features.new_zeros(
            self.num_aux
        )

        route_mass_full[
            active_aux_indices
        ] = route_mass

        # 将本 batch 路由质量归一化为使用率。
        usage = flat_features.new_zeros(
            self.num_aux
        )

        usage[
            active_aux_indices
        ] = (
            route_mass
            / route_mass.sum().clamp_min(
                self.eps
            )
        )

        self.aux_usage_ema.mul_(
            self.usage_momentum
        ).add_(
            usage.to(
                device=self.aux_usage_ema.device,
                dtype=self.aux_usage_ema.dtype
            ),
            alpha=1.0 - self.usage_momentum
        )

        self.num_updates.add_(1)

        return {
            "num_normal_features": int(
                flat_features.shape[0]
            ),
            "num_candidates": int(
                candidates.shape[0]
            ),
            "threshold": threshold,
            "route_mass": route_mass_full,
            "usage_ema": self.aux_usage_ema.clone(),
            "aux_initialized": (
                self.aux_initialized.clone()
            )
        }

    @torch.no_grad()
    def reset_aux(self):
        """
        只重置 AUX。

        BN 主中心不属于本模块，因此不需要也不能重置。
        """
        self.aux_centers.zero_()
        self.aux_initialized.zero_()
        self.aux_usage_ema.zero_()
        self.num_updates.zero_()
