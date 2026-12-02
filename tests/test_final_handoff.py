"""Gate the remaining 13 routes without silently retrying or skipping a failed pilot."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('handoff_check', ROOT / 'scripts/check_delivery.py')
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)


def records(phase):
    cases = [{'class': 'model-user-matrix.spec.ts', 'name': name, 'status': 'PASS', 'reason': None}
             for name in sorted(check.FINAL_NAMES[phase])]
    return {'total': len(cases), 'passed': len(cases), 'failed': 0, 'skipped': 0, 'cases': cases}


def test_exact_previous_failure_scope_and_regexes():
    assert len(check.FINAL_NAMES['pilot']) == 1
    assert len(check.FINAL_NAMES['remaining']) == 12
    assert check.FINAL_NAMES['pilot'].isdisjoint(check.FINAL_NAMES['remaining'])
    assert set.union(*check.FINAL_NAMES.values()) == set(check.CLOSE_MATRIX + [check.CLOSE_XLSX])
    assert check.CLOSE_HISTORY not in set.union(*check.FINAL_NAMES.values())
    collected = [*check.CLOSE_MATRIX, check.CLOSE_XLSX, check.CLOSE_HISTORY,
                 'three-row schema example can be replaced explicitly with the full practice dataset']
    # Playwright joins the describe and test titles; the exact receipt gate separately
    # checks the reporter's original names, not just the grep filter.
    names = {n: n.replace(' › ', ' ') for n in collected}
    assert {n for n, t in names.items() if re.search(check.FINAL_PILOT_GREP, t)} == check.FINAL_NAMES['pilot']
    assert {n for n, t in names.items() if re.search(check.FINAL_REMAINING_GREP, t) and not re.search(check.FINAL_PILOT_GREP, t)} == check.FINAL_NAMES['remaining']


@pytest.mark.parametrize('phase', ['pilot', 'remaining'])
def test_gate_rejects_missing_wrong_skipped_failed_duplicate_cases(phase):
    counts = records(phase)
    assert check.final_handoff_case_gate(counts, phase)
    assert not check.final_handoff_case_gate(None, phase)
    assert not check.final_handoff_case_gate({**counts, 'cases': counts['cases'][:-1]}, phase)
    assert not check.final_handoff_case_gate({**counts, 'cases': counts['cases']+[counts['cases'][0]]}, phase)
    wrong = [{**counts['cases'][0], 'name': check.CLOSE_HISTORY}, *counts['cases'][1:]]
    assert not check.final_handoff_case_gate({**counts, 'cases': wrong}, phase)
    assert not check.final_handoff_case_gate({**counts, 'failed': 1}, phase)
    assert not check.final_handoff_case_gate({**counts, 'skipped': 1}, phase)
    assert not check.final_handoff_case_gate({**counts, 'passed': 0}, phase)


@pytest.mark.parametrize('pilot_outcome', ['PASS', 'FAIL', 'MISSING_XML', 'WRONG_CASE', 'SKIP'])
def test_sequential_browser_gate_with_injected_suite(tmp_path, pilot_outcome):
    # Orchestration-only test, not a simulated PASS of any product route.
    calls = []
    result = {'suites': {}}
    env = {}

    def suite(name, desc, command, cwd, xml):
        calls.append((name, command[:], env.copy()))
        phase = name.removeprefix('browser-ru-')
        counts = records(phase)
        if phase == 'pilot':
            if pilot_outcome == 'MISSING_XML': counts = None
            elif pilot_outcome == 'WRONG_CASE': counts['cases'][0]['name'] = check.CLOSE_HISTORY
            elif pilot_outcome == 'SKIP': counts['skipped'] = 1
            elif pilot_outcome == 'FAIL': counts['failed'] = 1
        result['suites'][name] = {'counts': counts, 'exit_code': 0 if pilot_outcome != 'FAIL' else 1}
        return pilot_outcome != 'FAIL'

    ok = check.run_final_handoff_browser(suite, result, env, tmp_path, 'node', 'cli.js', tmp_path)
    assert ok == (pilot_outcome == 'PASS')
    assert len(calls) == (2 if ok else 1)
    assert calls[0][0] == 'browser-ru-pilot'
    assert '--retries=0' in calls[0][1] and '--workers=1' in calls[0][1]
    assert calls[0][2]['VITE_RUFLEX_UI_LANG'] == 'ru'
    if ok:
        assert calls[1][0] == 'browser-ru-remaining'
        assert calls[1][1][calls[1][1].index('--grep-invert')+1] == check.FINAL_PILOT_GREP
        assert result['suites']['browser-ru-remaining']['required_case_gate'] == 'PASS'
    else:
        assert result['suites']['browser-ru-remaining']['status'] == 'NOT_RUN'
        assert 'not executed' in result['suites']['browser-ru-remaining']['reason']
