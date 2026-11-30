import importlib.util
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('restore_a01', ROOT / 'scripts/restore_a01_text_bytes.py')
restorer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(restorer)


def copy_protocol(tmp_path):
    root = tmp_path / 'a01'
    shutil.copytree(ROOT / 'research/a01_stability_aware_review', root,
                    ignore=shutil.ignore_patterns('artifacts', 'results', '__pycache__'))
    originals = {item['path']: (root / item['path']).read_bytes() for item in restorer.inspect(root)}
    for name, data in originals.items():
        (root / name).write_bytes(data.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n'))
    return root, originals


def test_restoration_preserves_frozen_identities_and_backup(tmp_path):
    root, originals = copy_protocol(tmp_path)
    before = {name: (root / name).read_bytes() for name in originals}
    backup = tmp_path / 'backup'
    restored = restorer.restore(root, backup)
    assert all(item['restore_needed'] for item in restored)
    for name, data in originals.items():
        assert (root / name).read_bytes() == data.replace(b'\r\n', b'\n')
        assert (backup / name).read_bytes() == before[name]
    assert not any(item['restore_needed'] for item in restorer.inspect(root))


def test_real_content_mutation_refuses_all_restoration(tmp_path):
    root, originals = copy_protocol(tmp_path)
    damaged = root / 'config/statistical_analysis_plan.json'
    damaged.write_bytes(damaged.read_bytes() + b' ')
    first = root / 'PROTOCOL.md'
    before = first.read_bytes()
    with pytest.raises(ValueError, match='content differs'):
        restorer.restore(root, tmp_path / 'backup')
    assert first.read_bytes() == before
    assert not (tmp_path / 'backup').exists()
