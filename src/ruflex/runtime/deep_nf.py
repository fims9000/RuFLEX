"""Bounded native Research adapter for the existing RuANFIS hierarchy.

All arrays supplied by FitRequest are TRAIN/VALIDATION only. Artifacts are
primitive config + tensor state in the existing RuANFIS bundle format; the
loader explicitly restricts PyTorch deserialization to weights-only.
"""
from __future__ import annotations

from io import BytesIO
from math import ceil, isfinite
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from ruflex.core.enums import TaskType
from ruflex.models.deep_fuzzy_feature_learning.model import DeepFuzzyFeatureLearningModel
from ruflex.models.specs import DecisionLayerSpec, HierarchicalModelSpec, StageSpec, TransparentBlockSpec
from ruflex.training.config import FineTuningOptions, ModelTrainingConfig, RefinementOptions
from ruflex.runtime.contracts import FitRequest, FitResult, PredictionRequest, PredictionResult
from ruflex.runtime.errors import RuntimeIncompatibleError
from ruanfis.serialization import deserialize_model_config, serialize_model_config

KIND = "deep_fuzzy_feature_learning"
ADAPTER = "native_deep_fuzzy_feature_learning"
MODES = ("final_only", "all_stages", "raw_and_final", "raw_and_all_stages")
DEFAULTS = {"hidden_stages": 2, "group_size": 2, "concepts_per_block": 2, "max_rule_arity": 2,
            "max_rules": 8, "decision_input_mode": "final_only", "rule_generation_mode": "prototype",
            "max_epochs": 20, "learning_rate": .01, "batch_size": 32, "patience": 8}
CONSTRAINTS = {
    "hidden_stages": {"minimum": 1, "maximum": 2},
    "group_size": {"minimum": 1, "maximum": 8},
    "concepts_per_block": {"minimum": 1, "maximum": 4},
    "max_rule_arity": {"minimum": 1, "maximum": 3},
    "max_rules": {"minimum": 1, "maximum": 32},
    "decision_input_mode": {"enum": list(MODES)},
    "rule_generation_mode": {"enum": ["prototype", "prototype_coverage"]},
    "max_epochs": {"minimum": 1, "maximum": 200},
    "learning_rate": {"exclusiveMinimum": 0.0, "maximum": 1.0},
    "batch_size": {"minimum": 1, "maximum": 100000},
    "patience": {"minimum": 1, "maximum": 200},
}
REPLAY_ATOL = 1e-5
REPLAY_RTOL = 1e-6


def effective_parameters(parameters: dict, feature_count: int) -> dict:
    p = {key: parameters.get(key, default) for key, default in DEFAULTS.items()}
    for key, constraint in CONSTRAINTS.items():
        value = p[key]
        if "enum" in constraint:
            ok = value in constraint["enum"]
        elif key == "learning_rate":
            ok = isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value) and 0 < value <= 1
        else:
            ok = type(value) is int and constraint["minimum"] <= value <= constraint["maximum"]
        if not ok:
            raise RuntimeIncompatibleError(f"Deep: invalid {key}={value!r}; expected {constraint}.")
    if not 2 <= feature_count <= 16:
        raise RuntimeIncompatibleError("Deep v1 requires 2–16 numeric input features.")
    if p["group_size"] > feature_count:
        raise RuntimeIncompatibleError("Deep group_size cannot exceed the number of input features.")
    widths = [min(p["group_size"], feature_count - i) for i in range(0, feature_count, p["group_size"])]
    first_dim = len(widths) * p["concepts_per_block"]
    dims = [first_dim]
    if p["hidden_stages"] == 2:
        widths.append(first_dim)
        dims.append(p["concepts_per_block"])
    mode = p["decision_input_mode"]
    decision_dim = (sum(dims) if mode in {"all_stages", "raw_and_all_stages"} else dims[-1]) + (feature_count if mode.startswith("raw_and_") else 0)
    widths.append(decision_dim)
    if max(widths) > 48:
        raise RuntimeIncompatibleError("Deep v1 allows at most 48 inputs to a fuzzy block; reduce concepts or increase group size.")
    if p["rule_generation_mode"] == "prototype_coverage":
        required = max(ceil(width / min(width, p["max_rule_arity"])) for width in widths)
        if p["max_rules"] < required:
            raise RuntimeIncompatibleError(f"Deep coverage needs at least {required} rules per block for this topology.")
    return p


def build_spec(X_train, feature_names, p):
    from ruflex.application.training import _make_input_variable, _make_concept_variable

    frame = pd.DataFrame(X_train, columns=feature_names)
    inputs = tuple(_make_input_variable(frame, name) for name in feature_names)
    # Use distinct identifiers for hidden concepts even if the dataset contains
    # similarly named columns. No reordering of the original feature schema.
    used = set(feature_names)
    def names(stage, block):
        result = []
        for k in range(p["concepts_per_block"]):
            name = f"h{stage}_b{block}_c{k+1}"
            while name in used:
                name = "_" + name
            used.add(name)
            result.append(name)
        return tuple(result)

    def block(stage, index, indices, variables):
        return TransparentBlockSpec(name=f"stage{stage}_block{index}", input_indices=indices,
            variables=variables, n_concepts=p["concepts_per_block"], concept_names=names(stage, index),
            max_rule_arity=min(len(variables), p["max_rule_arity"]), max_rules=p["max_rules"],
            rule_generation_mode=p["rule_generation_mode"])

    first = tuple(block(1, j + 1, tuple(range(i, min(i + p["group_size"], len(inputs)))), inputs[i:i+p["group_size"]])
                  for j, i in enumerate(range(0, len(inputs), p["group_size"])))
    stages = [StageSpec("stage1", first)]
    concepts = [tuple(_make_concept_variable(name) for b in first for name in b.concept_names)]
    if p["hidden_stages"] == 2:
        second = block(2, 1, tuple(range(len(concepts[0]))), concepts[0])
        stages.append(StageSpec("stage2", (second,)))
        concepts.append(tuple(_make_concept_variable(name) for name in second.concept_names))
    mode = p["decision_input_mode"]
    decision_variables = (inputs if mode.startswith("raw_and_") else ()) + (
        tuple(v for group in concepts for v in group) if mode in {"all_stages", "raw_and_all_stages"} else concepts[-1])
    decision = DecisionLayerSpec(name="deep_decision", variables=decision_variables, output_dim=1,
        output_names=("target",), max_rule_arity=min(len(decision_variables), p["max_rule_arity"]),
        max_rules=p["max_rules"], rule_generation_mode=p["rule_generation_mode"])
    return HierarchicalModelSpec(input_dim=len(inputs), stages=tuple(stages), decision_layer=decision, decision_input_mode=mode)


def fit_deep(request: FitRequest) -> FitResult:
    from ruflex.application.training import _seed_everything
    if request.task != "regression":
        raise RuntimeIncompatibleError("Deep v1 supports regression only.")
    p = effective_parameters(request.validated_parameters, len(request.feature_names))
    _seed_everything(request.training_seed)
    spec = build_spec(request.X_train, request.feature_names, p)
    model = DeepFuzzyFeatureLearningModel(spec)
    config = ModelTrainingConfig(task_type=TaskType.REGRESSION, use_bootstrap_initialization=True,
        use_stagewise_pretraining=False, refinement=RefinementOptions(cycles=1),
        fine_tuning=FineTuningOptions(max_epochs=p["max_epochs"], learning_rate=p["learning_rate"],
            batch_size=p["batch_size"], patience=p["patience"], device="cpu"))
    summary = model.fit(SimpleNamespace(train_features=request.X_train, train_targets=request.y_train,
        validation_features=request.X_validation, validation_targets=request.y_validation), config)
    raw = model.predict(request.X_validation).reshape(-1)
    if not np.isfinite(raw).all():
        raise RuntimeIncompatibleError("Deep fit returned non-finite VALIDATION predictions.")
    trained = serialize_model_config(model.backend_model)
    model_spec = {**spec.to_dict(), "topology_version": 1, "effective_parameters": p, "trained_config": trained,
        "fit_binding": {"split_identity": request.split_identity, "split_seed": request.split_seed,
                        "training_seed": request.training_seed, "preprocessing_identity": request.preprocessing_identity}}
    metadata = {"format": "ruflex.deep-nf/v1", "adapter_version": "1", "task": request.task,
        "feature_columns": list(request.feature_names), "preprocessing_identity": request.preprocessing_identity,
        "split_identity": request.split_identity, "training_seed": request.training_seed, "split_seed": request.split_seed,
        "model_spec": model_spec}
    buffer = BytesIO()
    torch.save({"config": trained, "state_dict": model.backend_model.state_dict(), "metadata": metadata}, buffer)
    history = summary.to_dict()
    history["effective_training_config"] = config.to_dict()
    history["effective_batch_size"] = min(p["batch_size"], len(request.X_train))
    history["parameter_count"] = sum(v.numel() for v in model.backend_model.parameters() if v.requires_grad)
    return FitResult(serialized_artifact=buffer.getvalue(), artifact_media_type="application/x-pytorch-model",
        model_spec=model_spec, training_summary=history, trajectory=history["history"], validation_raw_predictions=raw.tolist())


def load_deep(request: PredictionRequest, *, generator=None, require_exact_parameters: bool = False):
    """Replay only the exact persisted, locally produced artifact (no refit)."""
    try:
        payload = torch.load(BytesIO(request.artifact), map_location="cpu", weights_only=True)
        meta = payload["metadata"]
        if not isinstance(meta, dict) or not isinstance(payload["config"], dict) or not isinstance(payload["state_dict"], dict):
            raise ValueError("Invalid native bundle mapping")
    except Exception as error:
        raise RuntimeIncompatibleError("Deep artifact is not a trusted weights-only RuFLEX bundle.") from error
    spec = {key: value for key, value in request.model_spec.items() if key != "model_kind"}
    if (meta.get("format") != "ruflex.deep-nf/v1" or meta.get("adapter_version") != "1"
        or request.task != "regression" or meta.get("task") != request.task
        or meta.get("feature_columns") != list(request.feature_names)
        or meta.get("preprocessing_identity") != request.preprocessing_identity
        or meta.get("model_spec") != spec or payload["config"] != spec.get("trained_config")
        or spec.get("fit_binding") != {key: meta.get(key) for key in ("split_identity", "split_seed", "training_seed", "preprocessing_identity")}):
        raise RuntimeIncompatibleError("Deep artifact does not match frozen topology, feature order or preprocessing.")
    try:
        backend = deserialize_model_config(payload["config"], generator=generator)
        state = payload["state_dict"]
        if require_exact_parameters:
            expected = backend.state_dict()
            if state.keys() != expected.keys() or any(not isinstance(state[k], torch.Tensor)
                    or state[k].layout != torch.strided or state[k].dtype != v.dtype or state[k].shape != v.shape
                    or not torch.isfinite(state[k]).all().item() for k, v in expected.items()):
                raise ValueError('Deep checkpoint has incompatible or non-finite tensor state.')
        backend.load_state_dict(state, strict=True)
        if require_exact_parameters and serialize_model_config(backend) != payload['config']:
            raise ValueError('Deep checkpoint config disagrees with its stored tensors.')
    except Exception as error:
        raise RuntimeIncompatibleError("Deep artifact weights and trained topology are incompatible.") from error
    backend.eval()
    return backend


def predict_deep(request: PredictionRequest) -> PredictionResult:
    backend = load_deep(request)
    with torch.no_grad():
        raw = backend(torch.as_tensor(request.features, dtype=torch.float32)).reshape(-1).cpu().tolist()
    return PredictionResult(prediction=raw, score=raw)
