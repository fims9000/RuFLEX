"""Flat NF product membership selection, diagnostic snapshots and artifact binding.

The numerical primitives and optimizer live in the accepted ruanfis core.
Nothing here fits a transform, uses validation/test for initialization, or
constrains the learned sign of a Sigmoid term.
"""
from __future__ import annotations

from typing import Any

import torch

from ruflex.core.enums import MembershipKind, NormalizationMode, VariableRole
from ruflex.core.membership import SigmoidMembershipSpec
from ruflex.core.variables import VariableSpec


def validate_membership_kind(kind: str) -> str:
    if kind not in ("gaussian", "sigmoid"):
        raise ValueError("Flat NF membership_kind must be gaussian or sigmoid.")
    return kind


def sigmoid_input_variable(name, transformed_train, *, term_count=3, normalization=NormalizationMode.STANDARD):
    from ruanfis import SigmoidMembership
    mf = SigmoidMembership.from_train(
        transformed_train, n_terms=term_count,
        term_names=tuple(f"term_{i + 1}" for i in range(term_count)),
    )
    bounds = tuple(mf.working_range.tolist())
    return VariableSpec(name=name, membership=SigmoidMembershipSpec(
        centers=tuple(mf.centers.detach().tolist()), slopes=tuple(mf.slopes.detach().tolist()),
        working_range=bounds, term_names=mf.term_names,
    ), value_range=bounds, role=VariableRole.INPUT, normalization=normalization)


def sigmoid_concept_variable(name):
    # Hidden concepts are bounded by the architecture, not by raw holdout data.
    # Use the 01A complementary initialization on the declared [0,1] domain.
    import math
    magnitude = 2 * math.log(9)
    return VariableSpec(name=name, membership=SigmoidMembershipSpec(
        centers=(.5, .5), slopes=(-magnitude, magnitude), working_range=(0., 1.),
        term_names=("low", "high"),
    ), value_range=(0., 1.), role=VariableRole.HIDDEN_CONCEPT, normalization=NormalizationMode.NONE)


def spec_has_sigmoid(spec) -> bool:
    return any(v.membership.kind is MembershipKind.SIGMOID
               for v in (*spec.feature_block.variables, *spec.decision_layer.variables))


def _plain(tensor):
    return tensor.detach().cpu().tolist()


@torch.no_grad()
def sigmoid_snapshot(model, train_inputs):
    """Exact model state on TRAIN, plus descriptive fixed-domain diagnostics.

    Coverage is max membership, not proof of predictive influence. Report
    normalized rule sums without pretending they are exactly one (epsilon).
    """
    from ruanfis import SigmoidMembership, sigmoid_membership_diagnostics
    # Preserve the model's mode; no stochastic operations or optimizer calls.
    mode = model.training
    model.eval()
    try:
        device = next(model.parameters()).device
        inputs = train_inputs.to(device=device)
        _, trace = model.forward_with_trace(inputs)
        layers = [(connected.block, bt)
                  for stage, st in zip(model.stages, trace.stage_traces, strict=True)
                  for connected, bt in zip(stage.blocks, st.block_traces, strict=True)]
        layers.append((model.decision_layer, trace.decision_trace))
        result = []
        for layer, lt in layers:
            raw, normalized = lt.raw_rule_weights, lt.normalized_rule_weights
            sums = raw.sum(dim=1)
            variables = []
            for variable in layer.variables:
                mf = variable.membership
                if isinstance(mf, SigmoidMembership):
                    variables.append({"name": variable.name, "terms": list(variable.term_names),
                                      "centers": _plain(mf.centers), "slopes": _plain(mf.slopes),
                                      **{k: _plain(v) for k, v in sigmoid_membership_diagnostics(mf, num_points=128).items()}})
            result.append({"name": layer.name, "variables": variables, "rows": len(inputs),
                           "min_raw_rule_sum": float(sums.min()), "max_raw_rule_sum": float(sums.max()),
                           "min_normalized_rule_sum": float(normalized.sum(dim=1).min()),
                           "max_normalized_rule_sum": float(normalized.sum(dim=1).max()),
                           "mean_rule_weights": _plain(normalized.mean(dim=0)),
                           "max_rule_weights": _plain(normalized.max(dim=0).values),
                           "low_activity_rules": int((normalized.mean(dim=0) < .01).sum()),
                           "near_zero_raw_sum_rows": int((sums <= layer.epsilon).sum()),
                           "epsilon": layer.epsilon})
        return {"role": "TRAIN", "grid_points": 128, "saturation_threshold": .01, "layers": result}
    finally:
        model.train(mode)


def sigmoid_product_fields(model, *, fit_binding: dict[str, Any]) -> dict[str, Any]:
    from ruanfis.serialization import serialize_model_config
    return {"membership_kind": "sigmoid", "trained_config": serialize_model_config(model.backend_model),
            "fit_binding": dict(fit_binding)}


def load_product_flat_model(path, model_spec: dict, *, preprocessing_identity=None, task=None, feature_names=None,
                            generator=None):
    """One checked product loader for prediction, gradient XAI and inspection.

    Old Gaussian specs/bundles have no new fields and keep their old replay
    path. For Sigmoid check the fitted native bundle against the initial spec,
    declared type and trained config, and bind it to preprocessing/task/order.
    """
    from ruanfis.serialization import load_model_bundle
    from ruflex.models.flat_nf.model import FlatNeuroFuzzyModel
    from ruflex.models.specs import ShallowModelSpec
    spec = ShallowModelSpec.from_dict(model_spec)
    model = FlatNeuroFuzzyModel(spec)
    bundle = load_model_bundle(path, map_location="cpu", generator=generator)
    kind = validate_membership_kind(model_spec.get("membership_kind", "gaussian"))
    native_sigmoid = "sigmoid_schema_version" in bundle.config
    if kind == "sigmoid" or spec_has_sigmoid(spec) or native_sigmoid:
        if kind != "sigmoid" or not spec_has_sigmoid(spec) or not native_sigmoid:
            raise ValueError("Flat NF membership selection disagrees with persisted bundle.")
        if bundle.config != model_spec.get("trained_config"):
            raise ValueError("Flat NF trained membership configuration disagrees with persisted bundle.")
        binding = model_spec.get("fit_binding")
        meta = bundle.metadata or {}
        if not isinstance(binding, dict) or binding != meta.get("fit_binding") or meta.get("membership_kind") != "sigmoid":
            raise ValueError("Flat NF Sigmoid fit binding disagrees with persisted bundle.")
        if preprocessing_identity is not None and binding.get("preprocessing_identity") != preprocessing_identity:
            raise ValueError("Flat NF Sigmoid preprocessing identity mismatch.")
        if task is not None and meta.get("task") != task:
            raise ValueError("Flat NF Sigmoid task mismatch.")
        if feature_names is not None and meta.get("feature_columns") != list(feature_names):
            raise ValueError("Flat NF Sigmoid feature order mismatch.")
        expected = [*spec.feature_block.variables, *spec.decision_layer.variables]
        trained = [v for stage in bundle.model.stages for block in stage.blocks for v in block.block.variables]
        trained.extend(bundle.model.decision_layer.variables)
        if len(expected) != len(trained):
            raise ValueError("Flat NF Sigmoid variable count mismatch.")
        from ruanfis import SigmoidMembership
        for initial, actual in zip(expected, trained, strict=True):
            if (initial.membership.kind is not MembershipKind.SIGMOID or not isinstance(actual.membership, SigmoidMembership)
                or initial.name != actual.name or initial.term_names != actual.term_names
                or tuple(torch.tensor(initial.membership.working_range, dtype=actual.membership.working_range.dtype).tolist()) != tuple(actual.membership.working_range.tolist())):
                raise ValueError("Flat NF Sigmoid initial and trained variable schemas disagree.")
    model.backend_model = bundle.model
    return model


def validate_run_membership(run):
    """Cross-check durable TrainingRun and declaration before product replay."""
    if run.model_kind != "flat_neuro_fuzzy" or run.adapter_key not in (None, "native_flat_neuro_fuzzy"):
        return
    params = (run.declared_training_config or {}).get("parameters", {})
    kind = validate_membership_kind(run.model_spec.get("membership_kind", "gaussian"))
    if params.get("membership_kind", "gaussian") != kind:
        raise ValueError("Flat NF TrainingRun membership selection mismatch.")
    if kind == "sigmoid":
        expected = {"split_identity": run.split.split_identity, "split_seed": run.split_seed,
                    "training_seed": run.training_seed, "preprocessing_identity": run.preprocessing_artifact_sha256}
        if run.model_spec.get("fit_binding") != expected:
            raise ValueError("Flat NF Sigmoid TrainingRun fit binding mismatch.")
