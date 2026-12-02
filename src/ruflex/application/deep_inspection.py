"""Read and retain actual forward traces of saved native Deep runs.

This is not a second training or model store. Research owns the run/evaluation
binding and ArtifactStore owns the selected inspection record.
"""
from __future__ import annotations

import math
import numpy as np
import torch

from ruflex.application.artifacts import ArtifactRef, ArtifactStore
from ruflex.application.model_runtime import frozen_numeric_validation_inputs
from ruflex.runtime.contracts import PredictionRequest
from ruflex.runtime.deep_nf import ADAPTER, KIND, REPLAY_ATOL, REPLAY_RTOL, load_deep

SCHEMA = "ruflex.native-deep-trace/v1"
ACTIVITY_LIMIT = 512


def inspect_run(root, run, evaluation, source_row: int) -> dict:
    if run.model_kind != KIND or run.adapter_key != ADAPTER or not evaluation:
        raise ValueError("Choose a saved native Deep VALIDATION run.")
    rows, matrix = frozen_numeric_validation_inputs(root, run)
    if source_row not in rows:
        raise ValueError("Choose a frozen VALIDATION source row; TEST is not used for inspection.")
    index = rows.index(source_row)
    selected = evaluation.prediction_preview[index]
    if selected.source_row != source_row:
        raise ValueError("Deep inspection row alignment mismatch.")
    with ArtifactStore(root).open(ArtifactRef(sha256=run.model_artifact_sha256)) as handle:
        backend = load_deep(PredictionRequest(task=run.task, feature_names=tuple(run.feature_columns),
            features=matrix[index:index+1], artifact=handle.read(), model_spec=run.model_spec,
            preprocessing_identity=run.preprocessing_artifact_sha256))
    # Deterministic bounded observed activity, including the selected row.
    activity_indices = list(range(min(ACTIVITY_LIMIT, len(rows))))
    if index not in activity_indices:
        activity_indices[-1] = index
    position = activity_indices.index(index)
    inputs = torch.as_tensor(matrix[activity_indices], dtype=torch.float32)
    with torch.no_grad():
        predictions, trace = backend.forward_with_trace(inputs)
    prediction = float(predictions[position, 0])
    if not math.isclose(prediction, selected.prediction, rel_tol=REPLAY_RTOL, abs_tol=REPLAY_ATOL):
        raise ValueError("Deep native trace prediction does not replay the frozen VALIDATION prediction.")
    layers = []
    blocks = [(stage.name, connected.input_indices.tolist(), connected.block, block_trace, True)
        for stage, stage_trace in zip(backend.stages, trace.stage_traces, strict=True)
        for connected, block_trace in zip(stage.blocks, stage_trace.block_traces, strict=True)]
    blocks.append(("decision", list(range(backend.decision_layer.input_dim)), backend.decision_layer, trace.decision_trace, False))
    for stage_name, indices, layer, evidence, hidden in blocks:
        normalized = evidence.normalized_rule_weights.cpu().numpy()
        raw = evidence.raw_rule_weights.cpu().numpy()
        rule_outputs = evidence.rule_outputs[position].cpu().numpy()
        contributions = normalized[position, :, None] * rule_outputs
        # This is actual weighted rule reconstruction inside a single block,
        # not attribution of the end-to-end forecast to original features.
        output = evidence.outputs[position].cpu().numpy()
        if not np.allclose(contributions.sum(axis=0), output, atol=REPLAY_ATOL, rtol=REPLAY_RTOL):
            raise ValueError("Native fuzzy block trace does not reconstruct its output.")
        winners = normalized.argmax(axis=1)
        variables = []
        for variable, membership in zip(layer.variables, evidence.variable_traces, strict=True):
            mf = variable.membership
            variables.append({"name": variable.name, "terms": list(variable.term_names), "kind": type(mf).__name__,
                **{name: getattr(mf, name).detach().cpu().tolist() for name in ("centers", "spreads", "widths", "slopes") if hasattr(mf, name)},
                "selected_memberships": membership.memberships[position].cpu().tolist()})
        rules = []
        for i, rule in enumerate(layer.rule_base.rules):
            antecedents = [{"variable": layer.variables[a.variable_index].name, "term": layer.variables[a.variable_index].term_names[a.term_index]} for a in rule.antecedents]
            consequent = ({"values": layer.consequents[i].detach().cpu().tolist()} if hidden else
                          {"bias": layer.rule_bias[i].detach().cpu().tolist(), "weights": layer.rule_weights[i].detach().cpu().tolist()})
            rules.append({"index": i, "name": layer.rule_base.names[i], "antecedents": antecedents,
                "gate_probability": float(layer.rule_probabilities[i].detach()), "consequent": consequent,
                "mean_normalized_weight": float(normalized[:, i].mean()), "mean_raw_weight": float(raw[:, i].mean()),
                "max_normalized_weight": float(normalized[:, i].max()), "dominant_count": int((winners == i).sum()),
                "low_activity": bool(normalized[:, i].mean() < .01), "selected_raw_weight": float(raw[position, i]),
                "selected_normalized_weight": float(normalized[position, i]), "selected_rule_output": rule_outputs[i].tolist(),
                "selected_weighted_output": contributions[i].tolist()})
        covered = sorted({a["variable"] for r in rules for a in r["antecedents"]})
        layers.append({"stage_name": stage_name, "name": layer.name, "role": "feature" if hidden else "decision",
            "input_indices": indices, "variables": variables, "covered": covered,
            "missing": [v["name"] for v in variables if v["name"] not in covered], "rules": rules,
            "rule_count": len(rules), "output_names": list(layer.output_names),
            "selected_inputs": evidence.inputs[position].cpu().tolist(), "selected_outputs": output.tolist()})
    return {"schema": SCHEMA, "run_id": str(run.run_id), "evaluation_id": str(evaluation.evaluation_id),
        "model_artifact_sha256": run.model_artifact_sha256, "preprocessing_artifact_sha256": run.preprocessing_artifact_sha256,
        "role": "VALIDATION", "source_row": source_row, "row_identity": selected.row_identity,
        "prediction": prediction, "saved_prediction": selected.prediction, "target": selected.target,
        "replay_atol": REPLAY_ATOL, "replay_rtol": REPLAY_RTOL, "row_count": len(activity_indices),
        "validation_row_count": len(rows), "activity_source_rows": [rows[i] for i in activity_indices],
        "rule_generation_mode": run.model_spec["effective_parameters"]["rule_generation_mode"],
        "decision_input_mode": backend.decision_input_mode, "raw_feature_names": run.feature_columns,
        "z0": inputs[position].cpu().tolist(), "layers": layers, "trained_config": run.model_spec["trained_config"],
        "scientific_note": "Native forward trace, not causal/post-hoc attribution. Coverage is structural. Latent concepts are not expert-validated factors. Activity is descriptive on the listed VALIDATION observations (up to 512). Weighted rule outputs reconstruct each local block, not original-feature influence."}


def verify_saved_trace(trace: dict, run, evaluation) -> None:
    selected = next((r for r in evaluation.prediction_preview if r.source_row == trace.get("source_row")), None) if evaluation else None
    if (run.model_kind != KIND or not selected or trace.get("schema") != SCHEMA or trace.get("role") != "VALIDATION"
        or trace.get("run_id") != str(run.run_id) or trace.get("evaluation_id") != str(evaluation.evaluation_id)
        or trace.get("model_artifact_sha256") != run.model_artifact_sha256
        or trace.get("preprocessing_artifact_sha256") != run.preprocessing_artifact_sha256
        or trace.get("row_identity") != selected.row_identity or trace.get("target") != selected.target
        or trace.get("saved_prediction") != selected.prediction
        or trace.get("trained_config") != run.model_spec.get("trained_config")
        or trace.get("decision_input_mode") != run.model_spec.get("decision_input_mode")
        or not math.isclose(trace.get("prediction", math.nan), selected.prediction, rel_tol=REPLAY_RTOL, abs_tol=REPLAY_ATOL)):
        raise ValueError("Saved Deep inspection does not bind to its frozen run/evaluation/row.")
