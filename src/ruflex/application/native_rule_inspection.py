"""Read-only native parameter inspection of one verified trained artifact."""
import torch
import hashlib
import json
from pathlib import Path
from uuid import UUID

from ruflex.application.strict_expert_rules import _source, _preprocessing, _revision, _load_model


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _structure_hash(backend) -> str:
    # Only learned values are excluded; topology, input routing, antecedent
    # indices, membership family/minima, names and output dimensions remain.
    from ruanfis.serialization import serialize_model_config
    config = serialize_model_config(backend)
    layers = [block for stage in config['stages'] for block in stage['blocks']]
    for layer in [*layers, config['decision_layer']]:
        for variable in layer['variables']:
            membership = variable['membership']
            for key in ('centers', 'spreads', 'widths', 'slopes'):
                membership.pop(key, None)
        for rule in layer['rule_base']:
            rule.pop('gate_init')
    return hashlib.sha256(_canonical(config).encode()).hexdigest()


def inspect_native_rules(root: Path, run_id: UUID, revision_id: UUID | None = None) -> dict:
    run = _source(root, run_id)
    _preprocessing(root, run)
    revision = _revision(root, run, revision_id) if revision_id else None
    digest = revision.model_sha256 if revision else run.model_artifact_sha256
    model = _load_model(root, run, digest, require_exact_parameters=True, generator=torch.Generator(device='cpu'))
    backend = model.backend_model
    layers = []
    for stage_index, stage in enumerate(backend.stages):
        for block_index, connected in enumerate(stage.blocks):
            layers.append((f'stages.{stage_index}.blocks.{block_index}.block', connected.block,
                           'hidden', stage.name))
    layers.append(('decision_layer', backend.decision_layer, 'decision', None))
    records = iter(model.export_rule_records(decimals=17))
    result = []
    for address, layer, kind, stage in layers:
        rules = []
        for index, name in enumerate(layer.rule_base.names):
            record = next(records)
            if record.rule_index != index or record.block_name != layer.name:
                raise ValueError('Native rule descriptions do not align with the selected model tensors.')
            parameters = {}
            metadata = {}
            for key in ('rule_logits', 'raw_consequents', 'rule_weights', 'rule_bias'):
                value = getattr(layer, key, None)
                if value is not None:
                    key_address = f'{address}.{key}[{index}]'
                    parameters[key_address] = value[index].detach().cpu().tolist()
                    metadata[key_address] = {'dtype': str(value.dtype), 'shape': list(value[index].shape)}
            rules.append({
                'rule_id': hashlib.sha256(f'{digest}:{address}:{index}'.encode()).hexdigest(),
                'rule_index': index, 'rule_name': name, 'antecedent': record.antecedent,
                'consequent': record.consequent, 'gate_probability': record.gate_probability,
                'parameters': parameters, 'parameter_metadata': metadata,
            })
        variables = []
        for index, variable in enumerate(layer.variables):
            membership = variable.membership
            parameters = {}
            metadata = {}
            for key, value in membership.named_parameters():
                key_address = f'{address}.variables.{index}.membership.{key}'
                parameters[key_address] = value.detach().cpu().tolist()
                metadata[key_address] = {'dtype': str(value.dtype), 'shape': list(value.shape)}
            effective = {key: getattr(membership, key).detach().cpu().tolist()
                         for key in ('centers', 'spreads', 'widths', 'slopes')
                         if hasattr(membership, key)}
            variables.append({'name': variable.name, 'terms': list(variable.term_names),
                              'membership_kind': type(membership).__name__,
                              'parameters': parameters, 'parameter_metadata': metadata,
                              'effective_parameters': effective})
        result.append({'address': address, 'kind': kind, 'stage_name': stage,
                       'block_name': layer.name, 'variables': variables, 'rules': rules})
    rules_hash = hashlib.sha256(_canonical(result).encode()).hexdigest()
    return {'schema_version': 1, 'rules_sha256': rules_hash,
            'source_run_id': str(run_id), 'revision_id': str(revision_id) if revision_id else None,
            'model_sha256': digest, 'preprocessing_sha256': run.preprocessing_artifact_sha256,
            'feature_columns': run.feature_columns, 'editable': False, 'layers': result,
            'structure_sha256': _structure_hash(backend),
            'scope': 'Exact stored native parameters. Input-layer conditions use normalized features; decision-layer conditions may use hidden concepts. Gate probability is not sample-specific contribution.'}


def compare_native_parameters(root: Path, run_id: UUID, revision_id: UUID) -> dict:
    run = _source(root, run_id)
    revision = _revision(root, run, revision_id)
    baseline = inspect_native_rules(root, run_id, revision.parent_revision_id)
    candidate = inspect_native_rules(root, run_id, revision_id)
    changes = compare_native_snapshots(baseline, candidate)
    return {'source_run_id': str(run_id), 'revision_id': str(revision_id),
            'parent_revision_id': str(revision.parent_revision_id) if revision.parent_revision_id else None,
            'parent_model_sha256': baseline['model_sha256'], 'model_sha256': candidate['model_sha256'],
            'changes': [{'address': item.address, 'before': item.before, 'after': item.after}
                        for item in changes],
            'scope': 'Exact stored parameter values only; no quality or behavior improvement is inferred.'}


def compare_native_snapshots(baseline: dict, candidate: dict):
    """Compare exact raw tensors by address, not model-bound native rule IDs."""
    from ruflex.domain.expert_comparison import NativeParameterChange

    def values(snapshot):
        result = {}
        metadata = {}
        for layer in snapshot['layers']:
            for item in [*layer['rules'], *layer['variables']]:
                parameters, meta = item['parameters'], item['parameter_metadata']
                if parameters.keys() != meta.keys() or result.keys() & parameters.keys():
                    raise ValueError('Native parameter addresses or metadata are inconsistent.')
                result.update(parameters)
                metadata.update(meta)
        return result, metadata

    required = ('schema_version', 'source_run_id', 'preprocessing_sha256',
                'feature_columns', 'structure_sha256')
    if any(key not in snapshot for snapshot in (baseline, candidate) for key in required):
        raise ValueError('Native comparison snapshot structure binding is missing.')
    before, before_metadata = values(baseline)
    after, after_metadata = values(candidate)
    if (before.keys() != after.keys() or before_metadata != after_metadata
            or baseline['schema_version'] != 1
            or any(baseline[key] != candidate[key] for key in required)):
        raise ValueError('Native model structures do not align (architecture, preprocessing, schema or tensor metadata).')
    return tuple(NativeParameterChange(address=key, before=before[key], after=after[key],
                                      metadata=before_metadata[key])
                 for key in before if _canonical(before[key]) != _canonical(after[key]))
