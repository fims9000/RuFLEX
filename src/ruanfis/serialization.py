from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .blocks import SugenoDecisionLayer, TransparentFuzzyBlock
from .memberships import FuzzyVariable, GaussianMembership, GeneralizedBellMembership, SigmoidMembership
from .model import DeepFuzzyFeatureModel
from .rules import Antecedent, RuleBase, RuleSpec
from .stages import ConnectedFuzzyBlock, FuzzyStage


@dataclass(frozen=True)
class LoadedModelBundle:
    model: DeepFuzzyFeatureModel
    config: dict[str, Any]
    metadata: dict[str, Any] | None


def _tensor_to_list(values: torch.Tensor) -> list[float]:
    return [float(value) for value in values.detach().cpu().tolist()]


def _serialize_membership(membership: GaussianMembership | GeneralizedBellMembership | SigmoidMembership) -> dict[str, Any]:
    if isinstance(membership, GaussianMembership):
        return {
            "kind": "gaussian",
            "term_names": list(membership.term_names),
            "centers": _tensor_to_list(membership.centers),
            "spreads": _tensor_to_list(membership.spreads),
            "min_spread": float(membership.min_spread),
        }
    if isinstance(membership, GeneralizedBellMembership):
        return {
            "kind": "generalized_bell",
            "term_names": list(membership.term_names),
            "centers": _tensor_to_list(membership.centers),
            "widths": _tensor_to_list(membership.widths),
            "slopes": _tensor_to_list(membership.slopes),
            "min_width": float(membership.min_width),
            "min_slope": float(membership.min_slope),
        }
    if isinstance(membership, SigmoidMembership):
        result = {
            "kind": "sigmoid",
            "version": 1,
            "term_names": list(membership.term_names),
            "centers": _tensor_to_list(membership.centers),
            "slopes": _tensor_to_list(membership.slopes),
            "working_range": _tensor_to_list(membership.working_range),
        }
        # Reuse constructor validation; reject nonfinite learned parameters or
        # invalid domain instead of emitting a non-replayable specification.
        _deserialize_membership(result, dtype=membership.centers.dtype)
        return result
    raise TypeError(f"Unsupported membership type: {type(membership)!r}.")


def _deserialize_membership(
    config: dict[str, Any], *, dtype: torch.dtype = torch.float32,
) -> GaussianMembership | GeneralizedBellMembership | SigmoidMembership:
    kind = config["kind"]
    if kind == "gaussian":
        return GaussianMembership(
            centers=config["centers"],
            spreads=config["spreads"],
            term_names=config.get("term_names"),
            min_spread=config.get("min_spread", 1e-3),
        )
    if kind == "generalized_bell":
        return GeneralizedBellMembership(
            centers=config["centers"],
            widths=config["widths"],
            slopes=config["slopes"],
            term_names=config.get("term_names"),
            min_width=config.get("min_width", 1e-3),
            min_slope=config.get("min_slope", 1e-2),
        )
    if kind == "sigmoid":
        if type(config.get("version")) is not int or config["version"] != 1:
            raise ValueError("Unsupported Sigmoid specification version.")
        return SigmoidMembership(
            centers=config["centers"], slopes=config["slopes"],
            term_names=config["term_names"], working_range=config["working_range"], dtype=dtype,
        )
    raise ValueError(f"Unsupported membership kind: {kind}.")


def _serialize_variable(variable: FuzzyVariable) -> dict[str, Any]:
    return {
        "name": variable.name,
        "membership": _serialize_membership(variable.membership),
    }


def _deserialize_variable(config: dict[str, Any], *, dtype: torch.dtype = torch.float32) -> FuzzyVariable:
    return FuzzyVariable(
        name=config["name"],
        membership=_deserialize_membership(config["membership"], dtype=dtype),
    )


def _serialize_rule_base(layer: TransparentFuzzyBlock | SugenoDecisionLayer) -> list[dict[str, Any]]:
    rules = []
    gate_logits = layer.rule_logits.detach().cpu().tolist()
    for rule_index, rule in enumerate(layer.rule_base.rules):
        rules.append(
            {
                "name": rule.name,
                "gate_init": float(gate_logits[rule_index]),
                "antecedents": [
                    {
                        "variable_index": antecedent.variable_index,
                        "term_index": antecedent.term_index,
                    }
                    for antecedent in rule.antecedents
                ],
            }
        )
    return rules


def _deserialize_rule_base(config: list[dict[str, Any]]) -> RuleBase:
    return RuleBase(
        [
            RuleSpec(
                antecedents=tuple(
                    Antecedent(
                        variable_index=antecedent["variable_index"],
                        term_index=antecedent["term_index"],
                    )
                    for antecedent in rule["antecedents"]
                ),
                name=rule.get("name"),
                gate_init=rule.get("gate_init", 0.0),
            )
            for rule in config
        ]
    )


def serialize_model_config(model: DeepFuzzyFeatureModel) -> dict[str, Any]:
    stages = []
    for stage in model.stages:
        blocks = []
        for connected_block in stage.blocks:
            block = connected_block.block
            blocks.append(
                {
                    "name": block.name,
                    "input_indices": [int(index) for index in connected_block.input_indices.tolist()],
                    "variables": [_serialize_variable(variable) for variable in block.variables],
                    "rule_base": _serialize_rule_base(block),
                    "n_concepts": block.n_concepts,
                    "concept_names": list(block.output_names),
                }
            )
        stages.append({"name": stage.name, "blocks": blocks})

    decision = model.decision_layer
    config = {
        "input_dim": model.input_dim,
        "decision_input_mode": model.decision_input_mode,
        "stages": stages,
        "decision_layer": {
            "name": decision.name,
            "variables": [_serialize_variable(variable) for variable in decision.variables],
            "rule_base": _serialize_rule_base(decision),
            "output_dim": decision.output_dim,
            "output_names": list(decision.output_names),
        },
    }
    if any(isinstance(m, SigmoidMembership) for m in model.modules()):
        # Only Sigmoid bundles use the new schema. Old configs stay byte-for-byte
        # structurally identical. Native bundles support homogeneous float32/64.
        dtypes = {t.dtype for t in model.state_dict().values() if t.is_floating_point()}
        if len(dtypes) != 1 or not dtypes <= {torch.float32, torch.float64}:
            raise ValueError("Sigmoid bundles require homogeneous float32 or float64 tensors.")
        config["sigmoid_schema_version"] = 1
        config["parameter_dtype"] = "float64" if torch.float64 in dtypes else "float32"
        # Existing legacy configs omitted epsilon. New bundles must replay even
        # a nondefault value; this changes no rule computation.
        for stage_config, stage in zip(stages, model.stages, strict=True):
            for block_config, connected in zip(stage_config["blocks"], stage.blocks, strict=True):
                block_config["epsilon"] = _checked_epsilon(connected.block.epsilon)
        config["decision_layer"]["epsilon"] = _checked_epsilon(decision.epsilon)
    return config


def _checked_epsilon(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
        raise ValueError("Sigmoid model rule epsilon must be finite and positive.")
    return float(value)


def _config_has_sigmoid(config: dict[str, Any]) -> bool:
    layers = [config["decision_layer"]]
    layers.extend(block for stage in config["stages"] for block in stage["blocks"])
    return any(v["membership"]["kind"] == "sigmoid" for layer in layers for v in layer["variables"])


def deserialize_model_config(config: dict[str, Any], *, generator: torch.Generator | None = None) -> DeepFuzzyFeatureModel:
    has_sigmoid = _config_has_sigmoid(config)
    dtype = torch.float32
    if has_sigmoid:
        if type(config.get("sigmoid_schema_version")) is not int or config["sigmoid_schema_version"] != 1:
            raise ValueError("Unsupported Sigmoid model schema version.")
        dtype_name = config.get("parameter_dtype")
        if dtype_name not in ("float32", "float64"):
            raise ValueError("Unsupported Sigmoid model dtype.")
        dtype = torch.float64 if dtype_name == "float64" else torch.float32
    elif "sigmoid_schema_version" in config or "parameter_dtype" in config:
        raise ValueError("Sigmoid model schema without a Sigmoid membership.")
    stages = []
    for stage_config in config["stages"]:
        blocks = []
        for block_config in stage_config["blocks"]:
            block = TransparentFuzzyBlock(
                name=block_config["name"],
                variables=[_deserialize_variable(variable, dtype=dtype) for variable in block_config["variables"]],
                rule_base=_deserialize_rule_base(block_config["rule_base"]),
                n_concepts=block_config["n_concepts"],
                concept_names=block_config.get("concept_names"),
                generator=generator,
                **({"epsilon": _checked_epsilon(block_config["epsilon"])} if has_sigmoid else {}),
            )
            blocks.append(
                ConnectedFuzzyBlock(
                    block=block,
                    input_indices=block_config["input_indices"],
                )
            )
        stages.append(FuzzyStage(name=stage_config["name"], blocks=blocks))

    decision_config = config["decision_layer"]
    decision_layer = SugenoDecisionLayer(
        name=decision_config["name"],
        variables=[_deserialize_variable(variable, dtype=dtype) for variable in decision_config["variables"]],
        rule_base=_deserialize_rule_base(decision_config["rule_base"]),
        output_dim=decision_config["output_dim"],
        output_names=decision_config.get("output_names"),
        generator=generator,
        **({"epsilon": _checked_epsilon(decision_config["epsilon"])} if has_sigmoid else {}),
    )
    model = DeepFuzzyFeatureModel(
        stages=stages,
        decision_layer=decision_layer,
        input_dim=config.get("input_dim"),
        decision_input_mode=config.get("decision_input_mode", "final_only"),
    )
    return model.to(dtype=dtype) if has_sigmoid else model


def _validate_sigmoid_state(model: DeepFuzzyFeatureModel, state: dict[str, torch.Tensor]) -> None:
    expected = model.state_dict()
    if not isinstance(state, dict) or state.keys() != expected.keys():
        raise ValueError("Sigmoid state keys do not match the model specification.")
    for name, tensor in state.items():
        reference = expected[name]
        if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided
                or tensor.shape != reference.shape or tensor.dtype != reference.dtype):
            raise ValueError(f"Invalid Sigmoid state tensor: {name}.")
        if not torch.isfinite(tensor).all().item():
            raise ValueError(f"Nonfinite Sigmoid state tensor: {name}.")


def _sigmoid_integrity(config: dict[str, Any], state: dict[str, torch.Tensor]) -> str:
    """Integrity checksum, not an authenticity signature; only safe tensor data."""
    digest = hashlib.sha256()
    digest.update(json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8"))
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        array = tensor.numpy()
        header = json.dumps([name, str(tensor.dtype), list(tensor.shape)], separators=(",", ":")).encode("utf-8")
        digest.update(len(header).to_bytes(8, "little"))
        digest.update(header)
        digest.update(array.astype(array.dtype.newbyteorder("<"), copy=False).tobytes())
    return digest.hexdigest()


def save_model_bundle(
    model: DeepFuzzyFeatureModel,
    path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    bundle = {
        "config": serialize_model_config(model),
        "state_dict": model.state_dict(),
        "metadata": metadata,
    }
    if "sigmoid_schema_version" in bundle["config"]:
        _validate_sigmoid_state(model, bundle["state_dict"])
        bundle["integrity_sha256"] = _sigmoid_integrity(bundle["config"], bundle["state_dict"])
    torch.save(bundle, Path(path))


def load_model_bundle(path: str | Path, map_location: str | torch.device | None = None, *,
                      generator: torch.Generator | None = None) -> LoadedModelBundle:
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    config = payload["config"]
    model = deserialize_model_config(config, generator=generator)
    if "sigmoid_schema_version" in config:
        state = payload["state_dict"]
        _validate_sigmoid_state(model, state)
        if payload.get("integrity_sha256") != _sigmoid_integrity(config, state):
            raise ValueError("Sigmoid bundle integrity checksum mismatch.")
        model.load_state_dict(state, strict=True)
        # The config duplicates trained memberships and gate values. Verify the
        # actual loaded tensors, not just keys/shapes, even with a valid digest.
        if serialize_model_config(model) != config:
            raise ValueError("Sigmoid specification disagrees with trained state.")
    else:
        if "integrity_sha256" in payload:
            raise ValueError("Sigmoid bundle integrity field without Sigmoid schema.")
        model.load_state_dict(payload["state_dict"])
    return LoadedModelBundle(
        model=model,
        config=config,
        metadata=payload.get("metadata"),
    )


def save_model_config_json(model: DeepFuzzyFeatureModel, path: str | Path) -> None:
    config = serialize_model_config(model)
    Path(path).write_text(json.dumps(config, indent=2), encoding="utf-8")


def load_model_config_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
