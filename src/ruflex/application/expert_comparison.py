"""Compare explicit saved expert revisions without persistence or inference."""
from hashlib import sha256
from pathlib import Path
from uuid import UUID

from ruflex._paths import filesystem_path
from ruflex.application.native_rule_inspection import (
    _canonical, compare_native_snapshots, inspect_native_rules,
)
from ruflex.application.strict_expert_rules import (
    _read_revision, _revision, _source, _verify_fine_tune_artifact,
)
from ruflex.domain.expert_comparison import (
    ComparedRevision, ExpertRevisionComparison, MandatoryBoundsDiff, ModifiedBound,
)


def compare_expert_revisions(root: Path, run_id: UUID, baseline_id: UUID,
                             candidate_id: UUID) -> ExpertRevisionComparison:
    run = _source(root, run_id)
    # ArtifactStore normally creates its storage directories on construction.
    # A history-only GET must not repair even a damaged project on read.
    for relative in ('artifacts/sha256', 'objects/artifacts'):
        if not (filesystem_path(root) / relative).is_dir():
            raise ValueError('Expert comparison artifact storage directory is missing.')
    baseline = _revision(root, run, baseline_id)
    candidate = baseline if baseline_id == candidate_id else _revision(root, run, candidate_id)
    # Both chains were structurally validated by _revision. Verify local model
    # provenance for every fine-tuning step, including inherited model artifacts
    # on later bounds-only edits. No training receipt or new job is required.
    checked = set()
    for selected in (baseline, candidate):
        child = selected
        while child.parent_revision_id is not None and child.revision_id not in checked:
            parent = _read_revision(root, run, child.parent_revision_id)
            if child.fine_tuning_epochs is not None:
                _verify_fine_tune_artifact(root, run, child, parent)
            checked.add(child.revision_id)
            child = parent
    before = inspect_native_rules(root, run_id, baseline_id)
    after = before if baseline_id == candidate_id else inspect_native_rules(root, run_id, candidate_id)

    def binding(revision, snapshot):
        # Bind the exact inspected artifact to the revision read for bounds.
        # Never infer identity from a model hash alone (bounds-only edits).
        if (snapshot['schema_version'] != 1 or snapshot['source_run_id'] != str(run_id)
                or snapshot['revision_id'] != str(revision.revision_id)
                or snapshot['model_sha256'] != revision.model_sha256
                or snapshot['preprocessing_sha256'] != revision.preprocessing_sha256):
            raise ValueError('Native snapshot does not match the selected expert revision.')
        return ComparedRevision(revision_id=revision.revision_id, model_sha256=revision.model_sha256,
                                preprocessing_sha256=revision.preprocessing_sha256,
                                rules_sha256=snapshot['rules_sha256'],
                                structure_sha256=snapshot['structure_sha256'],
                                mandatory_bounds_sha256=sha256(_canonical([
                                    rule.model_dump(mode='json') for rule in revision.rules]).encode()).hexdigest())

    left, right = binding(baseline, before), binding(candidate, after)
    changes = compare_native_snapshots(before, after)
    a = {rule.rule_id: rule for rule in baseline.rules}
    b = {rule.rule_id: rule for rule in candidate.rules}
    bounds = MandatoryBoundsDiff(
        added=tuple(rule for key, rule in b.items() if key not in a),
        removed=tuple(rule for key, rule in a.items() if key not in b),
        modified=tuple(ModifiedBound(rule_id=key, before=rule, after=b[key])
                       for key, rule in a.items() if key in b and
                       _canonical(rule.model_dump(mode='json')) != _canonical(b[key].model_dump(mode='json'))),
    )
    return ExpertRevisionComparison(source_run_id=run_id, baseline=left, candidate=right,
                                    mandatory_bounds=bounds, native_changes=changes)
