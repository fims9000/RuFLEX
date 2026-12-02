from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _inverse_softplus(values: Tensor) -> Tensor:
    return values + torch.log(-torch.expm1(-values))


def _as_column(inputs: Tensor) -> Tensor:
    if inputs.ndim == 1:
        return inputs.unsqueeze(-1)
    if inputs.ndim == 2 and inputs.size(-1) == 1:
        return inputs
    raise ValueError(f"Expected a vector or a single-column tensor, got shape {tuple(inputs.shape)}.")


class BaseMembershipFunction(nn.Module):
    def __init__(self, term_names: Sequence[str] | None = None) -> None:
        super().__init__()
        self._term_names = tuple(term_names) if term_names is not None else ()

    @property
    def n_terms(self) -> int:
        raise NotImplementedError

    @property
    def term_names(self) -> tuple[str, ...]:
        if self._term_names:
            return self._term_names
        return tuple(f"term_{index}" for index in range(self.n_terms))


class GaussianMembership(BaseMembershipFunction):
    def __init__(
        self,
        centers: Sequence[float],
        spreads: Sequence[float],
        term_names: Sequence[str] | None = None,
        min_spread: float = 1e-3,
    ) -> None:
        if len(centers) != len(spreads):
            raise ValueError("Centers and spreads must have the same length.")
        super().__init__(term_names=term_names)
        if term_names is not None and len(term_names) != len(centers):
            raise ValueError("The number of term names must match the number of centers.")
        centers_tensor = torch.as_tensor(centers, dtype=torch.float32)
        spreads_tensor = torch.as_tensor(spreads, dtype=torch.float32).clamp_min(min_spread + 1e-6)
        self.centers = nn.Parameter(centers_tensor.clone())
        self.min_spread = float(min_spread)
        self.raw_spreads = nn.Parameter(_inverse_softplus(spreads_tensor - self.min_spread))

    @property
    def n_terms(self) -> int:
        return int(self.centers.numel())

    @property
    def spreads(self) -> Tensor:
        return F.softplus(self.raw_spreads) + self.min_spread

    def forward(self, inputs: Tensor) -> Tensor:
        x = _as_column(inputs)
        diff = x - self.centers
        variances = self.spreads.pow(2).clamp_min(self.min_spread**2)
        return torch.exp(-(diff.pow(2)) / (2.0 * variances))


class GeneralizedBellMembership(BaseMembershipFunction):
    def __init__(
        self,
        centers: Sequence[float],
        widths: Sequence[float],
        slopes: Sequence[float],
        term_names: Sequence[str] | None = None,
        min_width: float = 1e-3,
        min_slope: float = 1e-2,
    ) -> None:
        if not (len(centers) == len(widths) == len(slopes)):
            raise ValueError("Centers, widths and slopes must have the same length.")
        super().__init__(term_names=term_names)
        if term_names is not None and len(term_names) != len(centers):
            raise ValueError("The number of term names must match the number of centers.")
        self.centers = nn.Parameter(torch.as_tensor(centers, dtype=torch.float32).clone())
        self.min_width = float(min_width)
        self.min_slope = float(min_slope)
        widths_tensor = torch.as_tensor(widths, dtype=torch.float32).clamp_min(min_width + 1e-6)
        slopes_tensor = torch.as_tensor(slopes, dtype=torch.float32).clamp_min(min_slope + 1e-6)
        self.raw_widths = nn.Parameter(_inverse_softplus(widths_tensor - self.min_width))
        self.raw_slopes = nn.Parameter(_inverse_softplus(slopes_tensor - self.min_slope))

    @property
    def n_terms(self) -> int:
        return int(self.centers.numel())

    @property
    def widths(self) -> Tensor:
        return F.softplus(self.raw_widths) + self.min_width

    @property
    def slopes(self) -> Tensor:
        return F.softplus(self.raw_slopes) + self.min_slope

    def forward(self, inputs: Tensor) -> Tensor:
        x = _as_column(inputs)
        normalized = ((x - self.centers) / self.widths).abs().clamp_min(1e-12)
        powers = normalized.pow(2.0 * self.slopes)
        return 1.0 / (1.0 + powers)


class SigmoidMembership(BaseMembershipFunction):
    """Trainable logistic terms with signed slopes and a fixed evaluation domain.

    The working range is for diagnostics/regularization only, never input clipping.
    Both centers and slopes are unconstrained trainable parameters.
    """

    def __init__(
        self,
        centers: Sequence[float],
        slopes: Sequence[float],
        term_names: Sequence[str] | None = None,
        *,
        working_range: Sequence[float],
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if isinstance(term_names, str):
            raise ValueError("Sigmoid term_names must be a sequence of names, not a string.")
        super().__init__(term_names=term_names)
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("Sigmoid dtype must be float32 or float64.")
        def real_tensor(values: Sequence[float]) -> Tensor:
            raw = torch.as_tensor(values)
            if raw.is_complex() or raw.dtype == torch.bool:
                raise ValueError("Sigmoid parameters must be real numbers.")
            return torch.as_tensor(values, dtype=dtype, device="cpu").detach().clone()

        centers_tensor = real_tensor(centers)
        slopes_tensor = real_tensor(slopes)
        bounds = real_tensor(working_range)
        if (centers_tensor.ndim != 1 or centers_tensor.numel() == 0
                or slopes_tensor.shape != centers_tensor.shape):
            raise ValueError("Sigmoid centers and slopes must be nonempty equal-length vectors.")
        if not all(torch.isfinite(t).all().item() for t in (centers_tensor, slopes_tensor, bounds)):
            raise ValueError("Sigmoid parameters and working range must be finite.")
        if (bounds.shape != (2,) or not bounds[0] < bounds[1]
                or not torch.isfinite(bounds[1] - bounds[0])):
            raise ValueError("Sigmoid working range must have two increasing finite endpoints and finite width.")
        if term_names is not None and (
            len(self._term_names) != centers_tensor.numel()
            or any(not isinstance(n, str) or not n.strip() for n in self._term_names)
            or len(set(self._term_names)) != len(self._term_names)
        ):
            raise ValueError("Sigmoid term names must be nonempty, unique and match the parameters.")
        self.centers = nn.Parameter(centers_tensor)
        self.slopes = nn.Parameter(slopes_tensor)
        self.register_buffer("working_range", bounds)

    @property
    def n_terms(self) -> int:
        return int(self.centers.numel())

    def forward(self, inputs: Tensor) -> Tensor:
        x = _as_column(inputs)
        return torch.sigmoid(self.slopes * (x - self.centers))

    @classmethod
    def from_train(
        cls,
        transformed_train: Tensor,
        n_terms: int = 2,
        term_names: Sequence[str] | None = None,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> "SigmoidMembership":
        """Initialize from one already-transformed TRAIN feature (no fitted scaler).

        Q05/Q95 define the fixed domain. Degenerate domains use a local fallback
        in transformed units. The complementary pair shares the midpoint;
        extra thresholds lie on the two halves, with outward-facing orientations.
        This is initialization only, not a constraint on subsequent learning.
        """
        import math

        if isinstance(n_terms, bool) or not isinstance(n_terms, int) or n_terms < 2:
            raise ValueError("Sigmoid TRAIN initialization requires at least two terms.")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("Sigmoid dtype must be float32 or float64.")
        raw = torch.as_tensor(transformed_train)
        if raw.is_complex() or raw.dtype == torch.bool:
            raise ValueError("Transformed TRAIN must contain real numbers.")
        values = _as_column(torch.as_tensor(transformed_train, dtype=torch.float64, device="cpu").detach()).flatten()
        if values.numel() == 0 or not torch.isfinite(values).all():
            raise ValueError("Transformed TRAIN must be nonempty and finite.")
        lo, hi = torch.quantile(values, torch.tensor([0.05, 0.95], dtype=torch.float64)).tolist()
        midpoint = lo / 2.0 + hi / 2.0
        width = hi - lo
        eps = torch.finfo(dtype).eps
        resolution = max(1e-3, 32 * eps * max(1.0, abs(lo), abs(hi)))
        if width < resolution:
            width = max(1.0, resolution)
            lo, hi = midpoint - width / 2.0, midpoint + width / 2.0
        if not math.isfinite(width) or width <= 0:
            raise ValueError("Transformed TRAIN range is not representable.")
        # At the domain endpoints the complementary terms take values 0.1/0.9.
        magnitude = (2.0 * math.log(9.0)) / width
        left_count = (n_terms - 1) // 2
        right_count = (n_terms - 2) // 2
        terms = [(lo + width * i / (2 * (left_count + 1)), -magnitude)
                 for i in range(1, left_count + 1)]
        terms += [(midpoint, -magnitude), (midpoint, magnitude)]
        terms += [(midpoint + width * i / (2 * (right_count + 1)), magnitude)
                  for i in range(1, right_count + 1)]
        return cls(
            centers=[c for c, _ in terms], slopes=[a for _, a in terms],
            term_names=term_names, working_range=(lo, hi), dtype=dtype,
        )


class FuzzyVariable(nn.Module):
    def __init__(self, name: str, membership: BaseMembershipFunction) -> None:
        super().__init__()
        self.name = name
        self.membership = membership

    @property
    def n_terms(self) -> int:
        return self.membership.n_terms

    @property
    def term_names(self) -> tuple[str, ...]:
        return self.membership.term_names

    def forward(self, inputs: Tensor) -> Tensor:
        return self.membership(inputs)

