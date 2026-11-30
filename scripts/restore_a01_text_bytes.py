"""Restore only line-ending damage that matches the existing frozen SHA-256.

Default is read-only. --restore requires a new backup directory. Frozen
identities and semantic content are never regenerated or changed.
"""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path


def inspect(root: Path) -> list[dict]:
    config = root / 'config'
    protocol = json.loads((config / 'locked_protocol.json').read_text(encoding='utf-8'))
    manifest = json.loads((config / 'locked_manifest.json').read_text(encoding='utf-8'))
    phase = json.loads((config / 'phase0_5_manifest.json').read_text(encoding='utf-8'))
    expected = {
        'PROTOCOL.md': protocol['protocol_document_sha256'],
        'config/pre_freeze_plan.json': protocol['pre_freeze_plan_sha256'],
        'config/dataset_specs.json': protocol['dataset_spec_sha256'],
        'config/model_specs.json': protocol['model_spec_sha256'],
        'config/locked_execution_plan.jsonl': protocol['execution_plan_sha256'],
        'config/locked_protocol.json': manifest['locked_protocol_sha256'],
        'config/statistical_analysis_plan.json': phase['statistical_analysis_plan_sha256'],
    }
    result = []
    for name, digest in expected.items():
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'Frozen file is missing or unsafe: {name}')
        original = path.read_bytes()
        candidate = original.replace(b'\r\n', b'\n')
        actual = hashlib.sha256(original).hexdigest()
        if actual != digest and hashlib.sha256(candidate).hexdigest() != digest:
            raise ValueError(f'{name}: content differs from frozen SHA-256; line-ending restoration refused.')
        result.append({'path': name, 'sha256': digest, 'restore_needed': actual != digest})
    return result


def restore(root: Path, backup: Path) -> list[dict]:
    records = inspect(root)  # Validate every candidate before any write.
    backup.mkdir(parents=True, exist_ok=False)
    for record in records:
        if record['restore_needed']:
            source = root / record['path']
            destination = backup / record['path']
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(source.read_bytes())
    for record in records:
        if record['restore_needed']:
            source = root / record['path']
            candidate = (backup / record['path']).read_bytes().replace(b'\r\n', b'\n')
            if source.read_bytes() != (backup / record['path']).read_bytes():
                raise ValueError('Frozen source changed during restoration; refusing overwrite.')
            descriptor, name = tempfile.mkstemp(prefix='.restore-a01-', dir=source.parent)
            temporary = Path(name)
            try:
                with os.fdopen(descriptor, 'wb') as stream:
                    stream.write(candidate)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, source)
            finally:
                temporary.unlink(missing_ok=True)
    assert not any(item['restore_needed'] for item in inspect(root))
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1] / 'research/a01_stability_aware_review')
    parser.add_argument('--restore', action='store_true')
    parser.add_argument('--backup-dir', type=Path)
    args = parser.parse_args()
    if args.restore and args.backup_dir is None:
        parser.error('--restore requires --backup-dir pointing to a new directory')
    print(json.dumps(restore(args.root, args.backup_dir) if args.restore else inspect(args.root), indent=2))
