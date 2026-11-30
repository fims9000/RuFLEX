"""Durable exact-request receipts for expert operations, without silent retries."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Callable
from contextlib import contextmanager
from uuid import UUID, uuid5

from pydantic import BaseModel

from ruflex._paths import filesystem_path


class ExpertRequestConflict(ValueError):
    pass


def _database(root: Path) -> Path:
    return filesystem_path(root) / 'analyses' / 'strict-expert-requests.sqlite'


@contextmanager
def _connect(root: Path):
    path = _database(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    try:
        with connection:
            connection.execute('''CREATE TABLE IF NOT EXISTS requests (
                request_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, operation TEXT NOT NULL,
                payload_hash TEXT NOT NULL, output_id TEXT NOT NULL,
                result_json TEXT, error TEXT)''')
            yield connection
    finally:
        connection.close()


def execute_expert_request(
    root: Path, run_id: UUID, request_id: UUID, operation: str,
    payload: dict, model: type[BaseModel],
    action: Callable[[UUID], BaseModel],
    *, legacy_fine_tune_payload: dict | None = None,
    recover_native: Callable[[UUID], BaseModel] | None = None,
) -> BaseModel:
    """Reserve once, publish once. A failed/pending operation never refits on retry."""
    canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False)
    digest = hashlib.sha256(canonical.encode()).hexdigest()
    # Only old epoch-only fine-tune receipts can match the historical hash.
    legacy_digest = None
    if operation == 'fine-tune' and legacy_fine_tune_payload is not None:
        legacy_digest = hashlib.sha256(json.dumps(legacy_fine_tune_payload, sort_keys=True,
            separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    output_id = uuid5(request_id, operation)
    with _connect(root) as connection:
        connection.execute('BEGIN IMMEDIATE')
        existing = connection.execute('SELECT run_id,operation,payload_hash,output_id,result_json,error '
                                      'FROM requests WHERE request_id=?', (str(request_id),)).fetchone()
        if recover_native is not None:
            if operation != 'native_parameter_edit':
                raise ValueError('Only deterministic native edits can replay before publication.')
            identity = (str(run_id), operation, digest, str(output_id))
            if existing and existing[:4] != identity:
                raise ExpertRequestConflict('Request ID is bound to a different native edit.')
            if not existing:
                connection.execute('INSERT INTO requests VALUES (?,?,?,?,?,NULL,NULL)', (str(request_id), *identity))
                connection.commit()  # A crash must retain the request binding and its reserved output ID.
                connection.execute('BEGIN IMMEDIATE')
            saved = filesystem_path(root) / 'analyses' / 'strict-expert-rules' / str(run_id) / 'revisions' / f'{output_id}.json'
            receipt = connection.execute('SELECT result_json FROM requests WHERE request_id=?',(str(request_id),)).fetchone()[0]
            if saved.is_file():
                result = recover_native(output_id)
                if receipt is not None and model.model_validate_json(receipt) != result:
                    raise ExpertRequestConflict('Native edit receipt differs from its published version.')
            elif receipt is not None:
                raise ExpertRequestConflict('Published native edit is missing.')
            else:
                result = action(output_id)  # Deterministic artifact, no fit. Serialized against other native commits.
            connection.execute('UPDATE requests SET result_json=?,error=NULL WHERE request_id=?',
                               (result.model_dump_json(), str(request_id)))
            return result
        if existing:
            legacy_match = legacy_digest is not None and existing[2] == legacy_digest
            if existing[:2] != (str(run_id), operation) or (existing[2] != digest and not legacy_match):
                raise ExpertRequestConflict('Request ID is already bound to a different expert operation.')
            # The object may have been atomically published before the receipt
            # transaction completed. Recover it; do not execute the operation.
            kind = 'predictions' if operation == 'predict' else 'batches' if operation in {'csv', 'validation'} else 'revisions'
            saved = filesystem_path(root) / 'analyses' / 'strict-expert-rules' / str(run_id) / kind / f'{output_id}.json'
            if saved.is_file():
                result = model.model_validate_json(saved.read_text(encoding='utf-8'))
                if existing[4] is not None and model.model_validate_json(existing[4]) != result:
                    raise ExpertRequestConflict('Published expert object does not match its request receipt.')
                if operation == 'fine-tune' and 'revision_id' in model.model_fields:
                    from ruflex.application.strict_expert_rules import _recover_fine_tune_revision
                    from ruflex.domain.strict_expert_rules import ExpertFineTuneConfig
                    try:
                        config = (ExpertFineTuneConfig.model_validate(payload['config'])
                                  if not legacy_match and 'config' in payload else None)
                        result = _recover_fine_tune_revision(root, run_id, output_id,
                                                             UUID(payload['revision_id']) if payload['revision_id'] is not None else None,
                                                             payload['epochs'], config)
                    except (OSError, ValueError, RuntimeError) as error:
                        raise ExpertRequestConflict('Published fine-tune does not match its frozen request.') from error
                if kind == 'batches':
                    from ruflex.application.expert_batches import load_expert_batch
                    result = load_expert_batch(root, run_id, output_id)
                else:
                    from ruflex.application.strict_expert_rules import expert_history
                    expert_history(root, run_id)
                connection.execute('UPDATE requests SET result_json=?,error=NULL WHERE request_id=?',
                                   (result.model_dump_json(), str(request_id)))
                return result
            if existing[4] is not None:
                # Only unit-test/generic results without domain object IDs may
                # live entirely in the receipt. Domain objects must resolve.
                if not any(name in model.model_fields for name in ('batch_id', 'revision_id', 'prediction_id')):
                    return model.model_validate_json(existing[4])
                raise ExpertRequestConflict('Published expert output is missing; refusing a stale receipt.')
            raise ExpertRequestConflict(existing[5] or
                'The request is running or was interrupted before publication. It will not execute again automatically.')
        connection.execute('INSERT INTO requests VALUES (?,?,?,?,?,NULL,NULL)',
                           (str(request_id), str(run_id), operation, digest, str(output_id)))
    try:
        result = action(output_id)
    except Exception as error:
        with _connect(root) as connection:
            connection.execute('UPDATE requests SET error=? WHERE request_id=?',
                               (str(error), str(request_id)))
        raise
    with _connect(root) as connection:
        connection.execute('UPDATE requests SET result_json=? WHERE request_id=?',
                           (result.model_dump_json(), str(request_id)))
    return result
