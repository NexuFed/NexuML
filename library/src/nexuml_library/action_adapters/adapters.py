"""Direct, bounded Gaussian and categorical deployment semantics."""

from math import isfinite

import torch
from pydantic import Field
from tensordict import TensorDict
from torch import nn
from torch.distributions import (
    AffineTransform,
    Categorical,
    Independent,
    Normal,
    TanhTransform,
    TransformedDistribution,
)

from nexuml.core.components import ActionAdapterDefinition
from nexuml.core.discovery import action_adapter
from nexuml.core.types import InteractionContract, TensorFieldContract


class BoundedNormal(Independent):
    """Tanh-squashed Gaussian shared by inference and TorchRL probability losses."""

    def __init__(self, loc, scale, low=None, high=None, min_scale=1e-4, *, unit_event_ndim=None):
        self.loc = loc
        base = Normal(loc, scale.clamp_min(min_scale))
        tanh = TanhTransform(cache_size=1)
        if unit_event_ndim is not None:
            # A [-1, 1] contract needs neither affine rounding nor device-side bounds checks.
            self.low, self.high = -1, 1
            upper = 1 - torch.finfo(loc.dtype).eps / 2
            self._lower_interior, self._upper_interior = -upper, upper
            super().__init__(TransformedDistribution(base, [tanh]), unit_event_ndim)
            return
        if low is None or high is None:
            raise ValueError("A bounded Gaussian requires both non-unit bounds")
        low, high = low.to(loc), high.to(loc)
        self.low = low
        self.high = high
        transformed = TransformedDistribution(
            base,
            [
                tanh,
                AffineTransform((low + high) / 2, (high - low) / 2),
            ],
        )
        super().__init__(transformed, low.ndim)
        affine = transformed.transforms[-1]
        unit = torch.nextafter(torch.ones_like(low), torch.zeros_like(low))
        self._lower_interior, self._upper_interior = affine(-unit), affine(unit)
        # Affine roundoff can still reach +/-1 on asymmetric or low-precision bounds.
        for _ in range(4):
            self._lower_interior = torch.where(
                affine.inv(self._lower_interior) <= -1,
                torch.nextafter(self._lower_interior, high),
                self._lower_interior,
            )
            self._upper_interior = torch.where(
                affine.inv(self._upper_interior) >= 1,
                torch.nextafter(self._upper_interior, low),
                self._upper_interior,
            )
        inverse_low, inverse_high = (
            affine.inv(self._lower_interior),
            affine.inv(self._upper_interior),
        )
        if not (
            torch.isfinite(inverse_low).all()
            and torch.isfinite(inverse_high).all()
            and (inverse_low > -1).all()
            and (inverse_high < 1).all()
            and (self._lower_interior > low).all()
            and (self._upper_interior < high).all()
            and (self._lower_interior <= self._upper_interior).all()
        ):
            raise ValueError("Action bounds have no qualified floating-point Gaussian interior")

    def _interior(self, action):
        # Rounded endpoints have no finite inverse; keep stored-action likelihoods reproducible.
        return action.clamp(self._lower_interior, self._upper_interior)

    def sample(self, sample_shape=torch.Size()):
        return self._interior(super().sample(sample_shape))

    def rsample(self, sample_shape=torch.Size()):
        return self._interior(super().rsample(sample_shape))

    @property
    def deterministic_sample(self):
        return self._interior(
            (self.low + self.high) / 2 + (self.high - self.low) / 2 * self.loc.tanh()
        )

    @property
    def mode(self):
        return self.deterministic_sample


@action_adapter("DirectActionAdapter")
class DirectActionAdapter(ActionAdapterDefinition):
    """Expose an already-produced action tensor under its contract key."""

    source_key: str = "action"
    action_key: str = "action"
    clip_to_bounds: bool = Field(default=False, exclude_if=lambda value: not value)

    def build(self, contract: InteractionContract) -> nn.Module:
        if self.action_key not in contract.actions:
            raise ValueError(f"Unknown action field {self.action_key!r}")
        if not self.clip_to_bounds:
            return _DirectAdapter(self.source_key, self.action_key)
        field = contract.actions[self.action_key]
        if (
            contract.action_space != "continuous"
            or not field.dtype.startswith("float")
            or not isinstance(field.low, float)
            or not isinstance(field.high, float)
            or not isfinite(field.low)
            or not isfinite(field.high)
        ):
            raise ValueError("Clipping requires finite scalar bounds on a floating-point action")
        return _DirectAdapter(self.source_key, self.action_key, (field.low, field.high))


class _DirectAdapter(nn.Module):
    def __init__(self, source_key, action_key, bounds=None):
        super().__init__()
        self.source_key, self.action_key = source_key, action_key
        self.bounds = bounds

    def forward(self, output, *, deterministic=True):
        action = output[self.source_key]
        bounds = getattr(self, "bounds", None)
        if bounds is not None and action.is_floating_point():
            # Keep nonfinite commands visible to the policy boundary validator.
            action = torch.where(torch.isfinite(action), action.clamp(*bounds), action)
        return TensorDict({self.action_key: action}, batch_size=output.batch_size)


@action_adapter("GaussianActionAdapter")
class GaussianActionAdapter(ActionAdapterDefinition):
    """Convert location/positive scale tensors into bounded continuous actions."""

    loc_key: str = "action_loc"
    scale_key: str = "action_scale"
    action_key: str = "action"
    min_scale: float = Field(default=1e-4, gt=0)

    def build(self, contract: InteractionContract) -> nn.Module:
        field = contract.actions[self.action_key]
        if contract.action_space != "continuous" or field.low is None or field.high is None:
            raise ValueError("Gaussian actions require a continuous contract with finite bounds")
        if not field.dtype.startswith("float") or not field.shape:
            raise ValueError("Gaussian actions require a floating-point tensor action shape")
        return _GaussianAdapter(self, field)


class _GaussianAdapter(nn.Module):
    distribution_class = BoundedNormal
    low: torch.Tensor
    high: torch.Tensor

    def __init__(self, definition: GaussianActionAdapter, field: TensorFieldContract):
        super().__init__()
        self.parameter_keys = {"loc": definition.loc_key, "scale": definition.scale_key}
        self.action_key = definition.action_key
        self.min_scale = definition.min_scale
        self._unit_event_ndim = len(field.shape) if field.low == -1 and field.high == 1 else None
        dtype = getattr(torch, field.dtype)
        for key in ("low", "high"):
            bound = torch.as_tensor(getattr(field, key), dtype=dtype)
            if bound.numel() == 1:
                bound = bound.expand(field.shape).clone()
            else:
                bound = bound.reshape(field.shape)
            self.register_buffer(key, bound)

    @property
    def distribution_kwargs(self):
        if self._unit_event_ndim is not None:
            return {"unit_event_ndim": self._unit_event_ndim, "min_scale": self.min_scale}
        return {"low": self.low, "high": self.high, "min_scale": self.min_scale}

    def forward(self, output, *, deterministic=True):
        distribution = BoundedNormal(
            loc=output[self.parameter_keys["loc"]],
            scale=output[self.parameter_keys["scale"]].clamp_min(self.min_scale),
            **self.distribution_kwargs,
        )
        action = distribution.mode if deterministic else distribution.sample()
        return TensorDict({self.action_key: action}, batch_size=output.batch_size)


@action_adapter("CategoricalActionAdapter")
class CategoricalActionAdapter(ActionAdapterDefinition):
    """Select the mode or sample a scalar categorical action from logits."""

    logits_key: str = "action_logits"
    action_key: str = "action"

    def build(self, contract: InteractionContract) -> nn.Module:
        field = contract.actions[self.action_key]
        if contract.action_space != "discrete" or field.dtype != "int64" or field.shape != ():
            raise ValueError("Categorical actions require a scalar int64 discrete contract")
        if field.num_values is None:
            raise ValueError("Categorical action contract requires num_values")
        return _CategoricalAdapter(self, field.num_values)


class _CategoricalAdapter(nn.Module):
    distribution_class = Categorical
    distribution_kwargs = {}

    def __init__(self, definition, num_values):
        super().__init__()
        self.parameter_keys = {"logits": definition.logits_key}
        self.action_key = definition.action_key
        self.num_values = num_values

    def forward(self, output, *, deterministic=True):
        logits = output[self.parameter_keys["logits"]]
        if logits.shape[-1] != self.num_values:
            raise ValueError(f"Categorical logits require {self.num_values} classes")
        distribution = Categorical(logits=logits)
        action = distribution.mode if deterministic else distribution.sample()
        return TensorDict({self.action_key: action}, batch_size=output.batch_size)
