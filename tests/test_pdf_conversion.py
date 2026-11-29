import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('article_q2_conversion_tests', ROOT / 'scripts/build_article_q2_package.py')
builder = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = builder
spec.loader.exec_module(builder)


def test_converter_success_without_pdf_does_not_publish_output(tmp_path, monkeypatch):
    source, output = tmp_path / 'source.docx', tmp_path / 'source.pdf'
    source.write_bytes(b'fixture')
    output.write_bytes(b'%PDF-stale')
    commands = []
    monkeypatch.setattr(builder.shutil, 'which', lambda name: 'office')
    def no_output(command, **options):
        commands.append((command, options))
    monkeypatch.setattr(builder.subprocess, 'run', no_output)
    status = builder.convert_docx_to_pdf(source, output)
    assert status.startswith('не собрано')
    assert not output.exists()
    command, options = commands[0]
    assert options['timeout'] == 120
    assert any(value.startswith('-env:UserInstallation=') for value in command)


def test_failed_conversion_report_does_not_claim_pdf_is_present(tmp_path, monkeypatch):
    monkeypatch.setattr(builder, 'BUILD_REPORT_PATH', tmp_path / 'report.md')
    builder.write_build_report({'source.pdf': 'не собрано автоматически (FileNotFoundError)'})
    report = (tmp_path / 'report.md').read_text(encoding='utf-8')
    assert 'не собрано автоматически' in report
    assert 'PDF-превью включены в пакет' not in report
