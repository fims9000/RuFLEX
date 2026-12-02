from __future__ import annotations

from itertools import combinations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .blocks import BaseFuzzyRuleLayer, TransparentFuzzyBlock
from .memberships import GaussianMembership, GeneralizedBellMembership, SigmoidMembership


def _zero_for(module: nn.Module) -> Tensor:
    try:
        parameter = next(module.parameters())
        return parameter.new_tensor(0.0)
    except StopIteration:
        return torch.tensor(0.0)


def rule_sparsity_penalty(module: nn.Module) -> Tensor:
    total = _zero_for(module)
    for submodule in module.modules():
        if isinstance(submodule, BaseFuzzyRuleLayer):
            total = total + torch.sigmoid(submodule.rule_logits).sum()
    return total


def weighted_rule_length_penalty(module: nn.Module) -> Tensor:
    total = _zero_for(module)
    for submodule in module.modules():
        if isinstance(submodule, BaseFuzzyRuleLayer):
            lengths = torch.tensor(
                submodule.rule_base.lengths,
                dtype=submodule.rule_logits.dtype,
                device=submodule.rule_logits.device,
            )
            total = total + (torch.sigmoid(submodule.rule_logits) * lengths).sum()
    return total


def membership_center_order_penalty(module: nn.Module, min_gap: float = 0.0) -> Tensor:
    total = _zero_for(module)
    target_gap = float(min_gap)
    # Sigmoid thresholds need not be ordered or distinct: the complementary
    # pair shares a center, and opposite orientations have different semantics.
    for submodule in module.modules():
        if isinstance(submodule, (GaussianMembership, GeneralizedBellMembership)) and submodule.n_terms > 1:
            gaps = submodule.centers[1:] - submodule.centers[:-1]
            total = total + torch.relu(target_gap - gaps).sum()
    return total


def concept_orthogonality_penalty(module: nn.Module) -> Tensor:
    total = _zero_for(module)
    for submodule in module.modules():
        if not isinstance(submodule, TransparentFuzzyBlock):
            continue
        if submodule.n_concepts <= 1:
            continue
        concept_vectors = F.normalize(submodule.consequents.transpose(0, 1), p=2.0, dim=1)
        gram = concept_vectors @ concept_vectors.transpose(0, 1)
        identity = torch.eye(
            gram.size(0),
            dtype=gram.dtype,
            device=gram.device,
        )
        total = total + ((gram - identity) ** 2).sum()
    return total


def concept_binarization_penalty(module: nn.Module) -> Tensor:
    total = _zero_for(module)
    for submodule in module.modules():
        if isinstance(submodule, TransparentFuzzyBlock):
            consequents = submodule.consequents
            total = total + (consequents * (1.0 - consequents)).mean()
    return total


def _membership_support_bounds(
    membership: GaussianMembership | GeneralizedBellMembership | SigmoidMembership,
) -> tuple[Tensor, Tensor]:
    if isinstance(membership, SigmoidMembership):
        return membership.working_range[0], membership.working_range[1]
    centers = membership.centers
    if isinstance(membership, GaussianMembership):
        radii = membership.spreads * 3.0
    else:
        radii = membership.widths * 2.5
    lower = (centers - radii).min()
    upper = (centers + radii).max()
    if float((upper - lower).abs().item()) < 1e-6:
        lower = lower - 1.0
        upper = upper + 1.0
    return lower, upper


def _membership_grid_values(
    membership: GaussianMembership | GeneralizedBellMembership | SigmoidMembership,
    num_points: int,
) -> Tensor:
    if num_points <= 1:
        raise ValueError("num_points must be greater than one.")
    lower, upper = _membership_support_bounds(membership)
    grid = torch.linspace(
        float(lower.detach().cpu().item()),
        float(upper.detach().cpu().item()),
        steps=num_points,
        dtype=membership.centers.dtype,
        device=membership.centers.device,
    )
    return membership(grid)


def membership_overlap_penalty(
    module: nn.Module,
    max_overlap: float = 0.35,
    num_points: int = 64,
) -> Tensor:
    total = _zero_for(module)
    target_overlap = float(max_overlap)
    for submodule in module.modules():
        if not isinstance(submodule, (GaussianMembership, GeneralizedBellMembership, SigmoidMembership)):
            continue
        if submodule.n_terms <= 1:
            continue
        values = _membership_grid_values(submodule, num_points=num_points)
        # Monotone terms can overlap even if they are nonadjacent in the term list.
        # This optional penalty measures joint activation, not geometric intersection.
        pairs = (combinations(range(submodule.n_terms), 2)
                 if isinstance(submodule, SigmoidMembership)
                 else ((left, left + 1) for left in range(submodule.n_terms - 1)))
        for left, right in pairs:
            overlap = (values[:, left] * values[:, right]).mean()
            total = total + torch.relu(overlap - target_overlap)
    return total


def membership_coverage_penalty(
    module: nn.Module,
    min_coverage: float = 0.6,
    num_points: int = 64,
) -> Tensor:
    total = _zero_for(module)
    target_coverage = float(min_coverage)
    for submodule in module.modules():
        if not isinstance(submodule, (GaussianMembership, GeneralizedBellMembership, SigmoidMembership)):
            continue
        values = _membership_grid_values(submodule, num_points=num_points)
        coverage = values.max(dim=1).values.mean()
        total = total + torch.relu(target_coverage - coverage)
    return total


@torch.no_grad()
def sigmoid_membership_diagnostics(
    membership: SigmoidMembership, num_points: int = 64, *, saturation: float = 0.01,
) -> dict[str, Tensor]:
    """Describe coverage, overlap and degeneracy on the fixed TRAIN domain.

    No thresholds or constraints are imposed on learning; saturation is solely a
    reporting threshold. Small term spans indicate a locally flat term, while a
    high saturated fraction may indicate a nearly step-like or inactive term.
    """
    if not isinstance(membership, SigmoidMembership):
        raise TypeError("Expected SigmoidMembership.")
    if not 0.0 < saturation < 0.5:
        raise ValueError("saturation must be strictly between zero and one half.")
    values = _membership_grid_values(membership, num_points)
    maxima = values.max(dim=1).values
    return {
        "working_range": membership.working_range.detach().clone(),
        "mean_coverage": maxima.mean(),
        "min_coverage": maxima.min(),
        "pairwise_overlap": values.T @ values / values.size(0),
        "term_span": values.max(dim=0).values - values.min(dim=0).values,
        "term_mean": values.mean(dim=0),
        "saturated_fraction": ((values <= saturation) | (values >= 1 - saturation)).to(values.dtype).mean(dim=0),
    }
