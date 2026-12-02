"""RuFLEX delivery check: persistent compatible FAST cache; independent clean FULL.
The candidate is always freshly extracted and verified. No user project is opened.
"""
from __future__ import annotations
import argparse, codecs, datetime, hashlib, json, os, platform, shutil, struct, subprocess, sys, tempfile, threading, time, tomllib, traceback, zipfile
from pathlib import Path, PurePosixPath
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from urllib.request import build_opener, ProxyHandler
import socket
HERE = Path(__file__).resolve().parent
def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def verify(root):
    inventory = {}
    for line in (root / 'MANIFEST.sha256').read_text(encoding='utf-8').splitlines():
        digest, name = line.split('  ', 1)
        parts = PurePosixPath(name)
        if parts.is_absolute() or '..' in parts.parts or '\\' in name or ':' in name or name in inventory:
            raise ValueError('Unsafe manifest member: ' + name)
        if sha(root / name) != digest:
            raise ValueError('Runtime hash mismatch: ' + name)
        inventory[name] = digest
    return inventory

def unpack(destination, descriptor):
    archive = HERE / descriptor['path']
    if sha(archive) != descriptor['sha256']:
        raise ValueError('Runtime ZIP hash mismatch')
    with zipfile.ZipFile(archive) as z:
        seen = set()
        for item in z.infolist():
            p = PurePosixPath(item.filename)
            if (not p.parts or p.parts[0] != 'RuFLEX_FINAL' or p.is_absolute() or '..' in p.parts
                or '\\' in item.filename or ':' in item.filename or item.filename.casefold() in seen
                or (item.external_attr >> 16) & 0o170000 == 0o120000):
                raise ValueError('Unsafe ZIP member: ' + item.filename)
            seen.add(item.filename.casefold())
        if z.testzip() is not None:
            raise ValueError('CRC failure')
        z.extractall(destination)
    root = destination / 'RuFLEX_FINAL'
    inventory = verify(root)
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
    if actual != set(inventory) | {'MANIFEST.sha256'}:
        raise ValueError('Runtime inventory mismatch')
    if descriptor.get("manifest_count",len(inventory)) != len(inventory): raise ValueError("Runtime manifest count mismatch")
    if descriptor.get("manifest_sha256",sha(root/"MANIFEST.sha256")) != sha(root/"MANIFEST.sha256"): raise ValueError("Runtime manifest hash mismatch")
    return root, inventory

def elapsed(start):
    seconds = int(time.monotonic() - start)
    return f'{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}'


def say(message):
    print(message, flush=True)


def run_live(command, cwd, env, log_path, label, *, heartbeat_seconds=15):
    """Tee exact child output to its original log and the console.

    A heartbeat confirms the child has not exited, not that it is making progress.
    Keep child exit codes authoritative; never infer PASS from output.
    """
    started = time.monotonic()
    stop = threading.Event()
    console_lock = threading.Lock()
    with log_path.open('wb') as out:
        with subprocess.Popen(command, cwd=cwd, env=env,
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as child:
            def heartbeat():
                while not stop.wait(heartbeat_seconds):
                    if child.poll() is not None:
                        break
                    with console_lock:
                        say(f'\n[В РАБОТЕ] {label} | время этапа: {elapsed(started)} | процесс ещё не завершился.')
            thread = threading.Thread(target=heartbeat, daemon=True)
            thread.start()
            try:
                assert child.stdout is not None
                decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
                while True:
                    chunk = child.stdout.read1(4096)
                    if not chunk:
                        break
                    out.write(chunk)
                    out.flush()
                    with console_lock:
                        print(decoder.decode(chunk), end='', flush=True)
                with console_lock:
                    print(decoder.decode(b'', final=True), end='', flush=True)
                return child.wait()
            finally:
                stop.set()
                thread.join()



def suite_counts(path):
    cases=ET.parse(path).findall('.//testcase')
    def record(c):
        fail=c.find('failure'); error=c.find('error'); skip=c.find('skipped')
        issue=fail if fail is not None else error if error is not None else skip
        reason=None
        if issue is not None:
            reason=issue.get('message') or (issue.text or '').strip() or None
        if skip is not None and not reason:
            reason=next((v.get('value') for v in c.findall('./properties/property') if v.get('name') in ('skip','skipReason','reason')),None)
        return {'name':c.get('name'),'class':c.get('classname'),'status':'FAIL' if fail is not None or error is not None else 'SKIP' if skip is not None else 'PASS','reason':reason}
    records=[record(c) for c in cases]
    return {'total':len(records),**{key:sum(c['status']==status for c in records) for key,status in [('passed','PASS'),('failed','FAIL'),('skipped','SKIP')]},'cases':records}


def browser_case_gate(counts, lang, mode):
    """Never silently accept skipped targeted cases or an unrun PRODUCT-04.
    FULL's EN pass collects RU-only suites; their explicit locale SKIPs must
    be matched by actual RU execution (checked across suites below).
    """
    if not counts or counts['failed']:return False
    cases=counts['cases']
    hydration=[c for c in cases if (c['class'] or '').endswith('dataset-file-hydration.spec.ts')]
    product04=[c for c in cases if 'PRODUCT-04 persists' in (c['name'] or '')]
    if lang=='ru' and (len(hydration)!=3 or any(c['status']!='PASS' for c in hydration)):return False
    if lang=='en' and (len(product04)!=1 or product04[0]['status']!='PASS'):return False
    skips=[c for c in cases if c['status']=='SKIP']
    return not skips if mode=='fast' or lang=='ru' else all(c['reason'] and ('ru' in c['reason'].lower() or 'russian' in c['reason'].lower()) for c in skips)


def locale_skip_reconciliation(en,ru):
    if not en or not ru:return False
    executed={(c['class'],c['name']) for c in ru['cases'] if c['status']=='PASS'}
    return all((c['class'],c['name']) in executed for c in en['cases'] if c['status']=='SKIP')


# CLOSE is a strictly scoped continuation of the accepted e40d33e FAST receipt.
# No other successful browser scenarios are rerun. The only shared product
# change is history, so the same history route is also executed in EN.
CLOSE_HISTORY = "a completed practice project can switch to the user's CSV without mixing saved results"
CLOSE_XLSX = "an uploaded XLSX trains a classifier with categories and missing values and reopens unchanged"
CLOSE_MATRIX = [f"each catalog model has a real Russian user route › {task} / {model}: data → fit → validation → explanation → final test → reopen"
    for task, models in [('binary_classification', ['logistic_regression','decision_tree','random_forest','gradient_boosting','mlp','flat_neuro_fuzzy']),
                         ('regression', ['linear_regression','decision_tree','random_forest','gradient_boosting','mlp','flat_neuro_fuzzy'])]
    for model in models]
CLOSE_NAMES = {'ru': set(CLOSE_MATRIX+[CLOSE_XLSX,CLOSE_HISTORY]), 'en': {CLOSE_HISTORY}}
CLOSE_GREP = {'ru': 'data → fit → validation → explanation → final test → reopen|'+CLOSE_XLSX+'|'+CLOSE_HISTORY, 'en': CLOSE_HISTORY}
BACKEND_CLOSE = ['tests/test_saved_analysis_history.py','tests/test_check_delivery.py']
UNIT_CLOSE = ['src/explorer/ProjectExplorer.test.tsx']
NODE_CLOSE = ['tests/analysis-history.test.mjs']


def close_case_gate(counts, lang):
    if not counts or counts['failed'] or counts['skipped']: return False
    cases=counts['cases']; expected=CLOSE_NAMES[lang]
    return (len(cases)==len(expected) and {c['name'] for c in cases}==expected
            and all((c['class'] or '').endswith('model-user-matrix.spec.ts') and c['status']=='PASS' for c in cases))


# FINAL-HANDOFF: only the 13 still-failed RU cases from de3bbbe.
# A complete classification pilot includes generation AND check, validation,
# final test, saved artifact and reopen. No retry and no next phase on pilot FAIL.
FINAL_PILOT = CLOSE_MATRIX[0]
FINAL_NAMES = {'pilot': {FINAL_PILOT}, 'remaining': set(CLOSE_MATRIX+[CLOSE_XLSX])-{FINAL_PILOT}}
FINAL_PILOT_GREP = FINAL_PILOT.split(' › ', 1)[1]+'$'
FINAL_REMAINING_GREP = 'data → fit → validation → explanation → final test → reopen$|'+CLOSE_XLSX+'$'


def final_handoff_case_gate(counts, phase):
    if not counts or counts['failed'] or counts['skipped']: return False
    cases=counts['cases']; expected=FINAL_NAMES[phase]
    return (counts['total']==counts['passed']==len(expected)==len(cases)
            and {c['name'] for c in cases}==expected
            and all((c['class'] or '').endswith('model-user-matrix.spec.ts') and c['status']=='PASS' for c in cases))


def run_final_handoff_browser(suite, result, env, logs, node, cli, frontend):
    result['browser_required']={phase:sorted(names) for phase,names in FINAL_NAMES.items()}
    result['suites']['browser-ru-remaining']={'status':'NOT_RUN','reason':'Pilot must pass in full first','expected_names':sorted(FINAL_NAMES['remaining'])}
    for phase in ('pilot','remaining'):
        name='browser-ru-'+phase;xml=logs/(name+'.xml');output=logs/name
        env.update(VITE_RUFLEX_UI_LANG='ru')
        command=[node,cli,'test','e2e/model-user-matrix.spec.ts','--grep',FINAL_PILOT_GREP if phase=='pilot' else FINAL_REMAINING_GREP]
        if phase=='remaining':command+=['--grep-invert',FINAL_PILOT_GREP]
        command+=['--config=playwright.config.ts','--reporter=line,junit','--trace','on','--retries=0','--workers=1','--output='+str(output)]
        passed=suite(name,'1/13: complete classification pilot' if phase=='pilot' else '2–13/13: remaining RU model routes and XLSX',command,frontend,xml)
        gate=passed and final_handoff_case_gate(result['suites'][name]['counts'],phase)
        result['suites'][name].update(required_case_gate='PASS' if gate else 'FAIL',expected_names=sorted(FINAL_NAMES[phase]))
        if not gate:
            if phase=='pilot':result['suites']['browser-ru-remaining']['reason']='Pilot failed or exact pilot evidence incomplete; not executed'
            return False
    return True


# Exact prior FULL failures, grouped by reproduced first point of failure.
RELEASE_QA_GROUPS = (
    ('study-stall', 'en', (
        ('training-evaluate.spec.ts', 'a near-exact regression Study remains visible through its metric chart and reopen'),
    )),
    ('fis-navigation', 'en', (
        ('centroid-semantics.spec.ts', 'CENTROID-01 exposes midpoint sampling and persists an explicit legacy selection'),
        ('expert-correction-recovery.spec.ts', 'PRODUCT-13 recovers a persisted TRAIN-only Sugeno correction without refitting'),
        ('expert-correction-recovery.spec.ts', 'TRAIN-only correction completion preserves a newer Sugeno editor draft'),
        ('expert-correction-recovery.spec.ts', 'an in-flight FIS save blocks a concurrent TRAIN-only expert refit'),
        ('fis-create-duplicate-guard.spec.ts', 'default FIS creation disables duplicate requests while the model is being created'),
        ('fis-save-concurrent-edit.spec.ts', 'edits made during a save remain as an unsaved draft'),
        ('fis-save-concurrent-edit.spec.ts', 'an undo made during save remains selected when the persisted result hydrates'),
        ('fis-save-concurrent-edit.spec.ts', 'exact retry after an uncertain FIS save preserves edits made while the retry is in flight'),
        ('fis-save-concurrent-edit.spec.ts', 'dataset range response cannot overwrite an FIS draft edited while it is pending'),
        ('fis-save-concurrent-edit.spec.ts', 'MATLAB import cannot race an in-flight FIS save'),
        ('fis-stale-result.spec.ts', 'FIS output is bound to the saved model revision and exact inputs'),
        ('product-golden-route.spec.ts', 'PRODUCT-01 persists data, builds an editable FIS, runs it and exposes exact trace'),
        ('response-surface-refresh.spec.ts', 'response surface refreshes when a fixed run input changes'),
    )),
    ('csv-editor', 'en', (
        ('csv-inspection-race.spec.ts', 'a late file inspection cannot replace the active inline CSV draft'),
        ('dataset-xlsx-import.spec.ts', 'Studio keeps the edited CSV draft separate from an inspected file'),
    )),
    ('dataset-identity', 'en', (
        ('dataset-xlsx-import.spec.ts', 'Studio imports XLSX with an explicit target and preserves it after rejection and reopen'),
        ('project-lifecycle.spec.ts', 'E2E-08 confirms a dataset contract in Data workspace and preserves it across reopen'),
    )),
    ('training-heading', 'en', (
        ('accessibility-baseline.spec.ts', 'accessibility baseline covers the primary Studio workspaces'),
        ('training-evaluate.spec.ts', 'PRODUCT-02 performs real neuro-fuzzy training, validation evaluation and reopen'),
    )),
    ('study-explorer', 'en', (
        ('multiseed-study-reopen.spec.ts', 'PRODUCT-03 persists a multi-seed Study and restores it through the project explorer'),
        ('study-varying-splits.spec.ts', 'a varying-split Study does not reuse a previously frozen fixed SplitContract'),
    )),
    ('project-properties', 'en', (
        ('project-lifecycle.spec.ts', 'E2E-01 creates a project and exposes it in Explorer and Properties'),
        ('project-lifecycle.spec.ts', 'E2E-02 saves metadata, closes, and reopens it'),
        ('project-lifecycle.spec.ts', 'serializes project save and metadata update writes'),
        ('project-lifecycle.spec.ts', 'E2E-02e shows and retries an unavailable project integrity check'),
        ('project-lifecycle.spec.ts', 'E2E-03 read-only opening disables mutating Studio controls'),
        ('training-evaluate.spec.ts', 'PRODUCT-02b retries a persisted decision-tree capability check without claiming unsupported'),
    )),
    ('pending-project', 'en', (
        ('project-lifecycle.spec.ts', 'serializes create and recent-project open requests'),
        ('project-open-race.spec.ts', 'project open is serialized before switching to another project'),
    )),
    ('project-shell', 'en', (
        ('project-lifecycle.spec.ts', 'E2E-04 future schema reports a controlled error'),
        ('project-lifecycle.spec.ts', 'E2E-06 Studio starts without a Streamlit execution path'),
    )),
    ('stability-evidence', 'en', (
        ('stability-lab.spec.ts', 'Stability Lab persists fixed-split multi-run evidence and its validation-only gate'),
    )),
    ('full-evidence', 'en', (
        ('product-evidence-capture.spec.ts', 'PRODUCT-EVIDENCE captures the frozen V1 Studio route from persisted objects'),
    )),
    ('synthetic-evidence', 'en', (
        ('synthetic-practice-route.spec.ts', 'a first-time user can persist synthetic evidence and apply a frozen final-test policy'),
    )),
    ('attribution', 'en', (
        ('training-evaluate.spec.ts', 'Studio traces a categorical tree sample through frozen ordinal codes and reopens it'),
    )),
    ('visual-shell', 'en', (
        ('visual-foundation.spec.ts', 'P0 visual foundation › light shell, minimum viewport, collapsed panels and keyboard focus'),
        ('visual-foundation.spec.ts', 'P0 visual foundation › dark shell and controlled offline error'),
    )),
    ('visual-compact', 'en', (
        ('studio-compact-shell.spec.ts', 'compact Studio keeps every workbench and optional panel reachable'),
    )),
    ('russian-context', 'ru', (
        ('dataset-library-history.spec.ts', 'soil regression and historical evaluation restore the exact older model without writing'),
    )),
    ('russian-explorer', 'ru', (
        ('practice-project-full-route.spec.ts', 'practice template persists data and reaches model, explanation and explicit final test'),
        ('release-russian-stability.spec.ts', 'Russian stability route freezes native evidence and reopens without duplicate writes'),
    )),
    ('visual-russian', 'ru', (
        ('studio-russian-ui.spec.ts', 'основной маршрут Studio отображается по-русски'),
    )),
)
RELEASE_NATIVE_CASE = ("pr01-close.spec.ts", "CLOSE reopen: saved positive Research")
# Exact remaining cases from WINDOWS_RECEIPT_20261201T200311016972Z.
# Each is independent, so a previous group failure no longer suppresses either
# of the two previously NOT_RUN cases. The native saved-Research case is separate.
RELEASE_FINAL_GROUPS = (
    ('training-heading', 'en', (
        ('training-evaluate.spec.ts', 'PRODUCT-02 performs real neuro-fuzzy training, validation evaluation and reopen'),
    )),
    ('synthetic-evidence', 'en', (
        ('synthetic-practice-route.spec.ts', 'a first-time user can persist synthetic evidence and apply a frozen final-test policy'),
    )),
    ('attribution', 'en', (
        ('training-evaluate.spec.ts', 'Studio traces a categorical tree sample through frozen ordinal codes and reopens it'),
    )),
    ('full-evidence', 'en', (
        ('product-evidence-capture.spec.ts', 'PRODUCT-EVIDENCE captures the frozen V1 Studio route from persisted objects'),
    )),
    ('visual-minimum', 'en', (
        ('visual-foundation.spec.ts', 'P0 visual foundation › light shell, minimum viewport, collapsed panels and keyboard focus'),
    )),
    ('visual-offline', 'en', (
        ('visual-foundation.spec.ts', 'P0 visual foundation › dark shell and controlled offline error'),
    )),
    ('visual-compact', 'en', (
        ('studio-compact-shell.spec.ts', 'compact Studio keeps every workbench and optional panel reachable'),
    )),
    ('russian-practice', 'ru', (
        ('practice-project-full-route.spec.ts', 'practice template persists data and reaches model, explanation and explicit final test'),
    )),
    ('russian-stability', 'ru', (
        ('release-russian-stability.spec.ts', 'Russian stability route freezes native evidence and reopens without duplicate writes'),
    )),
)


# Exact remaining three failures from WINDOWS_RECEIPT_20261201T203125973375Z.
# Reuse the existing isolated runner and exact JUnit gate; no native or other suites.
RELEASE_LAST_GROUPS = tuple(
    group for group in RELEASE_FINAL_GROUPS
    if group[0] in {'full-evidence', 'visual-compact', 'visual-offline'}
)


@contextmanager
def junit_destination(env, xml):
    """Isolate each reporter destination, including native configs.

    Playwright's environment variables override outputFile in config. Never
    inherit a previous suite's destination or read a pre-existing result.
    """
    keys = ('PLAYWRIGHT_JUNIT_OUTPUT_FILE','PLAYWRIGHT_JUNIT_OUTPUT_DIR','PLAYWRIGHT_JUNIT_OUTPUT_NAME')
    previous = {key: env[key] for key in keys if key in env}
    for key in keys: env.pop(key, None)
    try:
        if xml is not None:
            if xml.exists(): raise ValueError(f'JUnit destination already exists: {xml}')
            xml.parent.mkdir(parents=True, exist_ok=True)
            env[keys[0]] = str(xml.resolve())
        yield
    finally:
        for key in keys: env.pop(key, None)
        env.update(previous)


def release_case_gate(counts, expected):
    if not counts or counts['failed'] or counts['skipped']: return False
    cases = counts['cases']
    return (counts['total'] == counts['passed'] == len(cases) == len(expected)
            and {(c['class'], c['name']) for c in cases} == set(expected)
            and all(c['status'] == 'PASS' for c in cases))


def run_release_qa_browser(suite, result, env, logs, node, cli, frontend, groups=None):
    import re
    all_ok = True
    groups = RELEASE_QA_GROUPS if groups is None else groups
    result['browser_required'] = {group: {'lang':lang,'cases':cases} for group,lang,cases in groups}
    result['group_gates'] = {}
    for group, lang, cases in groups:
        env['VITE_RUFLEX_UI_LANG'] = lang
        pilot_ok = False
        group_ok = True
        for phase, expected in [('pilot', cases[:1]), ('remaining', cases[1:])]:
            if not expected: continue
            name = f'release-{lang}-{group}-{phase}'
            if phase == 'remaining' and not pilot_ok:
                result['suites'][name] = {'status':'NOT_RUN','reason':'Exact full pilot must PASS first','expected_cases':expected}
                group_ok = False
                continue
            xml=logs/(name+'.xml')
            specs=sorted({f'e2e/{spec}' for spec,_ in expected})
            # Playwright grep sees a space-joined full title; JUnit preserves
            # the describe separator. Match exact suffix and gate exact XML.
            grep='|'.join(re.escape(title.split(' › ')[-1])+'$' for _,title in expected)
            command=[node,cli,'test',*specs,'--grep',grep,'--config=playwright.config.ts',
                     '--reporter=line,junit','--trace','on','--retries=0','--workers=1',
                     '--update-snapshots=none','--output='+str(logs/name)]
            passed=suite(name,f'{group}: {phase} ({len(expected)} exact previous failures)',command,frontend,xml)
            gate=passed and release_case_gate(result['suites'][name]['counts'],expected)
            result['suites'][name].update(required_case_gate='PASS' if gate else 'FAIL',expected_cases=expected)
            if phase=='pilot': pilot_ok=gate
            group_ok=group_ok and gate
        result['group_gates'][group]='PASS' if group_ok else 'FAIL_OR_NOT_RUN'
        all_ok=all_ok and group_ok
    return all_ok


# FAST covers changed modules plus adjacent contracts, saved-model and UI routes.
BACKEND_FAST = ['tests/test_dataset_contract.py','tests/test_split_contract.py','tests/test_train_dataset_statistics.py',
    'tests/test_external_prediction.py','tests/test_training_product_route.py','tests/test_runtime_generic_training.py',
    'tests/test_studio_windows_launcher.py','tests/test_final_restore_jobs.py','tests/test_check_delivery.py',
    'tests/test_xai_frozen_background.py','tests/test_evidence_product_route.py','tests/test_fis_designer_domain.py',
    'tests/test_product_parity_routes.py','tests/test_final_restore_routes.py','tests/test_project_integrity.py',
    'tests/test_api_error_model.py','tests/test_plugins.py',
    'tests/test_runtime_model_adapter_matrix.py','tests/test_rigor_profiles.py',
    'tests/test_fis_interop.py','tests/test_runtime_entrypoint_plugin.py']
UNIT_FAST = ['src/features/training/EvaluationWorkspace.test.tsx','src/features/training/PredictionDistribution.test.ts',
    'src/features/training/formatEvidenceNumber.test.ts']
BROWSER_FAST = ['e2e/historical-analysis.spec.ts','e2e/external-prediction.spec.ts','e2e/action-inventory.spec.ts',
    'e2e/analysis-calibration-threshold.spec.ts','e2e/evidence-hydration.spec.ts','e2e/evidence-occlusion.spec.ts',
    'e2e/matlab-fis-import.spec.ts','e2e/explanation-reproducibility.spec.ts']
BROWSER_FAST_RU = ['e2e/historical-analysis.spec.ts','e2e/external-prediction.spec.ts','e2e/research-studio.spec.ts','e2e/research-deep.spec.ts',
    'e2e/dataset-file-hydration.spec.ts','e2e/model-user-matrix.spec.ts']
BROWSER_FULL_RU = list(dict.fromkeys(BROWSER_FAST_RU + ['e2e/studio-russian-ui.spec.ts','e2e/readable-russian-workflow.spec.ts',
    'e2e/model-user-matrix.spec.ts','e2e/dataset-library-history.spec.ts','e2e/practice-project-full-route.spec.ts',
    'e2e/model-choice-navigation.spec.ts','e2e/data-next-step.spec.ts','e2e/release-russian-stability.spec.ts']))
NODE_TESTS = ['tests/api-client.test.mjs','tests/node-version.test.mjs','tests/result-plots.test.mjs','tests/analysis-history.test.mjs','tests/mint-preview.test.mjs']


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def runtime_signature(root, node_version, npm_version, node_path=None):
    # Source SHA is intentionally NOT part of the dependency key. Exact lock,
    # project metadata, base interpreter and platform ARE. A changed source is
    # always freshly extracted; it never runs against a previous built dist.
    locks={}
    for path in [root/'pyproject.toml',root/'frontend/package.json',root/'frontend/package-lock.json',
                 *root.glob('requirements*.txt'),*root.glob('requirements*.lock'),*root.glob('*.lock')]:
        if path.is_file(): locks[path.relative_to(root).as_posix()]=sha(path)
    return {'cache_schema':1,'python':sys.version,'python_executable':str(Path(sys.executable).resolve()),'bits':struct.calcsize('P')*8,
        'platform':platform.system(),'machine':platform.machine(),'node':node_version,'npm':npm_version,
        'node_executable':str(node_path) if node_path else None,'lockfiles':locks}


def cache_matches(marker, signature, actual_freeze, actual_tree, actual_hidden_lock):
    return marker == {'signature':signature,'python_freeze_sha256':actual_freeze,
        'npm_tree_sha256':actual_tree,'node_modules_lock_sha256':actual_hidden_lock}


def dependency_specs(root):
    project=tomllib.loads((root/'pyproject.toml').read_text(encoding='utf-8'))['project']
    return project['dependencies']+project['optional-dependencies']['dev']+project['optional-dependencies']['studio']


def capture(command,cwd,env):
    return subprocess.check_output([str(p) for p in command],cwd=cwd,env=env,stderr=subprocess.PIPE)



@contextmanager
def native_start(root, env, log):
    # These fixed ports are part of the existing native specs. Refuse collisions,
    # never terminate any existing listener. START's owned Win32 job handles cleanup.
    for port in (18010,15174):
        with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
            sock.bind(('127.0.0.1',port))
    native_env={**env,'RUFLEX_API_PORT':'18010','RUFLEX_STUDIO_PORT':'15174','VITE_RUFLEX_UI_LANG':'ru','RUFLEX_NONINTERACTIVE':'1'}
    cmd=[os.environ.get('COMSPEC','cmd.exe'),'/d','/c','call',str(root/'START.cmd')]
    opener=build_opener(ProxyHandler({}))
    with log.open('wb') as output:
        child=subprocess.Popen(cmd,cwd=root,env=native_env,stdin=subprocess.PIPE,stdout=output,stderr=subprocess.STDOUT)
        try:
            deadline=time.monotonic()+120
            while time.monotonic()<deadline:
                if child.poll() is not None:raise RuntimeError('Native START exited before health checks')
                try:
                    with opener.open('http://127.0.0.1:18010/api/health',timeout=1) as r:
                        assert json.load(r)=={'status':'ok','service':'ruflex-studio'}
                    with opener.open('http://127.0.0.1:15174/',timeout=1) as r:
                        assert b'<html' in r.read().lower()
                    if b'RuFLEX Studio is ready' in log.read_bytes():break
                except (OSError,ValueError,AssertionError):pass
                time.sleep(.25)
            else:raise RuntimeError('Native START readiness timeout')
            say('START.cmd: API + Studio ready on isolated ports.');yield
        finally:
            if child.poll() is None:
                try:child.stdin.write(b'\n');child.stdin.flush();child.wait(timeout=25)
                except (OSError,subprocess.TimeoutExpired):
                    subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],stdout=output,stderr=subprocess.STDOUT,check=False);child.wait(timeout=10)
                    raise RuntimeError('Native START did not stop cleanly')
            if child.returncode!=0 or b'RuFLEX Studio stopped; owned services exited.' not in log.read_bytes():
                raise RuntimeError('Native START shutdown unverified; inspect log')


MINT_SCREENSHOT_NAMES = (
    '01_start_light.png','02_start_dark.png','03_project.png','04_data.png','05_models.png',
    '06_training_settings.png','07_training_result.png','08_validation.png','09_test_locked.png',
    '10_evidence.png','11_research.png','12_history.png','13_data_640_dark.png',
    '14_menu_640_dark.png','15_analysis_dark.png','16_data_schema.png',
    '17_fis_editor.png','18_fis_rules.png','19_external_prediction.png','20_evidence_advanced.png',
)


def mint_screenshot_receipt(folder):
    """Only fresh actual browser PNGs; never fill missing frames from references."""
    import struct
    files = []
    missing = []
    invalid = []
    for name in MINT_SCREENSHOT_NAMES:
        path = folder / name
        if not path.is_file():
            missing.append(name)
            continue
        header = path.read_bytes()[:24]
        size = (640,720) if name.startswith(('13_','14_')) else (1440,900)
        if len(header) != 24 or header[:8] != b'\x89PNG\r\n\x1a\n' or header[12:16] != b'IHDR' or struct.unpack('>II',header[16:24]) != size or path.stat().st_size < 1024:
            invalid.append(name)
            continue
        files.append({'name':name,'sha256':sha(path),'width':size[0],'height':size[1],'bytes':path.stat().st_size})
    unexpected = sorted(p.name for p in folder.glob('*.png') if p.name not in MINT_SCREENSHOT_NAMES)
    return {'status':'CAPTURED_PENDING_OWNER_REVIEW' if len(files)==len(MINT_SCREENSHOT_NAMES) and not unexpected else 'INCOMPLETE', 'expected':len(MINT_SCREENSHOT_NAMES),'captured':len(files),'missing':missing,'invalid':invalid,'unexpected':unexpected,'files':files}


# V14 targeted continuation of the actual 0bbe65e FULL receipt. The old
# V1.3 pixel references remain strict in normal FULL. Here capture actual
# frames for owner review and execute every following functional assertion.
POLISH_CASES = {'en': [('accessibility-baseline.spec.ts', 'accessibility baseline covers the primary Studio workspaces'), ('dataset-xlsx-import.spec.ts', 'Studio invalidates a stale CSV inspection when the candidate is edited'), ('studio-compact-shell.spec.ts', 'compact Studio keeps every workbench and optional panel reachable'), ('visual-foundation.spec.ts', 'P0 visual foundation › light shell, minimum viewport, collapsed panels and keyboard focus'), ('visual-foundation.spec.ts', 'P0 visual foundation › dark shell and controlled offline error'), ('studio-compact-shell.spec.ts', 'compact Data continuation remains a short reachable footer'), ('accessibility-baseline.spec.ts', 'dark Studio keeps the project entry readable')], 'ru': [('dataset-library-history.spec.ts', 'soil regression and historical evaluation restore the exact older model without writing'), ('dataset-library-history.spec.ts', 'equipment has ten features and real TreeSHAP and permutation SHAP'), ('dataset-library-history.spec.ts', 'neuro-fuzzy equipment exposes and executes GradientSHAP'), ('dataset-library-history.spec.ts', 'energy regression uses eight-feature data through the normal workflow'), ('studio-russian-ui.spec.ts', 'основной маршрут Studio отображается по-русски')]}
POLISH_MIN = {'glob': (14, 0, 6), 'minimatch': (11, 0, 8), 'ws': (8, 23, 0)}
# Permit the three dev dependencies and their existing transitive closure.
# The production tree and direct declarations/resolutions must stay identical.
POLISH_ALLOWED = set(POLISH_MIN) | {'minipass','path-scurry','@isaacs/nonrecursive-glob-match','brace-expansion','balanced-match','lru-cache'}

def polish_case_gate(counts, lang):
    if not counts or counts['failed'] or counts['skipped']: return False
    expected = set(POLISH_CASES[lang]); cases = counts['cases']
    return len(cases)==len(expected)==counts['total']==counts['passed'] and {(c['class'],c['name']) for c in cases}==expected and all(c['status']=='PASS' for c in cases)

def validate_polish_lock(before, after):
    import re
    if before.get('lockfileVersion')!=after.get('lockfileVersion') or before['packages']['']!=after['packages']['']:
        raise ValueError('npm root declarations changed')
    old,new=before['packages'],after['packages']
    direct=set(old[''].get('dependencies',{})) | set(old[''].get('devDependencies',{})) | set(old[''].get('optionalDependencies',{}))
    changed=[]; found=set()
    for path in sorted(set(old)|set(new)):
        a,b=old.get(path),new.get(path)
        if not path: continue
        name=path.rsplit('node_modules/',1)[-1]
        if b is not None and name in POLISH_MIN:
            found.add(name); match=re.fullmatch(r'(\d+)\.(\d+)\.(\d+)',b.get('version',''))
            if not match or tuple(map(int,match.groups()))<POLISH_MIN[name] or int(match[1])!=POLISH_MIN[name][0]:
                raise ValueError('Unpatched or unexpected major version: '+path)
        if a==b: continue
        if (a is not None and not a.get('dev')) or (b is not None and not b.get('dev')) or name in direct or name not in POLISH_ALLOWED:
            raise ValueError('Unexpected production/direct/unrelated lock change: '+path)
        changed.append({'path':path,'old':a,'new':b})
    if found!=set(POLISH_MIN): raise ValueError('Expected targeted dependency missing')
    return changed

def prepare_polish_runtime(root, inventory, delivery, logs, meta):
    """Use the exact lock resolved in the previous Windows receipt.

    No npm update, staging copy, manifest rewrite or dependency resolution here.
    Archive the same candidate tested, without including Python import caches.
    """
    descriptor = dict(meta['runtime'])
    archive = delivery / descriptor['path']
    if verify(root) != inventory:
        raise ValueError('Candidate inventory changed before check')
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
    if actual != set(inventory) | {'MANIFEST.sha256'}:
        raise ValueError('Unexpected files before fixed candidate check: '+str(sorted(actual-set(inventory)-{'MANIFEST.sha256'})))
    lockfile = root/'frontend/package-lock.json'
    build_lock = sha(lockfile)
    stage_meta = json.loads((root/'SOURCE_REVISION.json').read_text(encoding='utf-8'))
    if (build_lock != meta.get('resolved_lock_sha256') or
        build_lock != stage_meta.get('resolved_lock_sha256') or
        build_lock != inventory.get('frontend/package-lock.json') or
        stage_meta.get('source_sha') != meta.get('source_sha')):
        raise ValueError('Fixed security lock identity mismatch')
    lock = json.loads(lockfile.read_text(encoding='utf-8'))
    validate_polish_lock(lock, lock)
    build_id = meta['source_sha'][:7]+'-'+build_lock[:12]
    if sha(archive)!=descriptor['sha256']:
        raise ValueError('Fixed candidate archive hash mismatch')
    candidate=logs/f'RuFLEX_Windows_{build_id}_CHECK_CANDIDATE.zip'
    shutil.copy2(archive,candidate)
    if sha(candidate)!=descriptor['sha256']:
        raise ValueError('Fixed candidate copy hash mismatch')
    shutil.copy2(lockfile,logs/'package-lock.checked.json')
    descriptor.update(path=candidate.name, build_id=build_id, resolved_lock_sha256=build_lock)
    return descriptor


def main():
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(errors='replace')
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=('fast','full','close','final-handoff','release-qa-close','release-qa-final-fix','release-qa-last-three','v14-polish'),default='fast');ap.add_argument('--verify-only',action='store_true');ap.add_argument('--local-backend',action='store_true',help='Explicit Linux-only partial check, no Windows/browser claim');ap.add_argument('--delivery',type=Path,default=HERE);ap.add_argument('--receipt-dir',type=Path);ap.add_argument('--require-reuse',action='store_true',help='Fail instead of creating a new FAST cache; required for STABILIZE-03 Windows reuse evidence');args=ap.parse_args()
    delivery=args.delivery.resolve();receipt_dir=(args.receipt_dir or delivery).resolve();receipt_dir.mkdir(parents=True,exist_ok=True)
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');logs=receipt_dir/(('LOCAL_' if args.local_backend else 'WINDOWS_')+'RECEIPT_'+stamp);logs.mkdir()
    started=time.monotonic();result={'stage':'V14-FINAL-POLISH' if args.mode=='v14-polish' else 'V13-QA-LAST-THREE' if args.mode=='release-qa-last-three' else 'V13-QA-FINAL-FIX' if args.mode=='release-qa-final-fix' else 'V13-RELEASE-QA-CLOSE' if args.mode=='release-qa-close' else 'TECH-STABILIZE-03-FINAL-HANDOFF' if args.mode=='final-handoff' else 'V14-MINT-FULL-CHECK' if args.mode=='full' else 'TECH-STABILIZE-03-CLOSE','mode':args.mode.upper(),'status':'NOT_RUN','platform':platform.platform(),'python':sys.version,'machine':platform.machine(),'steps':[],'suites':{},'windows':'NOT_RUN','start_qualification':'NOT_RUN','mint_visual':{'status':'NOT_RUN','expected':len(MINT_SCREENSHOT_NAMES),'captured':0}}
    env={k.upper():v for k,v in os.environ.items()}
    for k in ('PYTHONHOME','PYTHONPATH','PIP_TARGET','PIP_PREFIX','PIP_USER','VIRTUAL_ENV','PLAYWRIGHT_CHROMIUM_EXECUTABLE','PLAYWRIGHT_BROWSERS_PATH','VITE_RUFLEX_UI_LANG','VITE_RUFLEX_API_URL','VITE_RUFLEX_WINDOWS_ALPHA','RUFLEX_PYTHON','RUFLEX_API_PORT','RUFLEX_STUDIO_PORT','RUFLEX_RESEARCH_DEMO_PROJECT','RUFLEX_RESEARCH_DEMO_OUTPUT','RUFLEX_PR01_AUTO_DIR','RUFLEX_MINT_SCREENSHOTS','RUFLEX_MINT_OWNER_REVIEW'):
        env.pop(k,None)
    # Prevent inherited capture modes or reporter paths from writing old evidence.
    for k in list(env):
        if k.startswith(('RUFLEX_CAPTURE_', 'RUFLEX_UPDATE_', 'PLAYWRIGHT_JUNIT_OUTPUT_')): env.pop(k,None)
    env.update(PYTHONUTF8='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PIP_DISABLE_PIP_VERSION_CHECK='1',PIP_NO_INPUT='1')
    work=None; lock=None; cache_python=None; before_freeze=None; root=None; inventory=None
    def run(name,description,command,cwd,required=False):
        label=f'[{len(result["steps"])+1}] {description}';cmd=[str(x) for x in command];say(f'\n{"="*64}\n{label} — НАЧАТО');say(subprocess.list2cmdline(cmd));say('Лог: '+str(logs/(name+'.log')))
        t=time.monotonic();step={'name':name,'command':cmd,'status':'FAIL','exit_code':None};result['steps'].append(step)
        code=run_live(cmd,cwd,env,logs/(name+'.log'),label);step.update(status='PASS' if code==0 else 'FAIL',exit_code=code,seconds=time.monotonic()-t)
        say(f'\n{label} — {step["status"]} | {elapsed(t)} | exit={code}')
        if required and code:raise RuntimeError(f'{name} failed; dependent stages NOT_RUN')
        return code==0
    def suite(name,description,command,cwd,xml=None):
        with junit_destination(env,xml):
            ok=run(name,description,command,cwd)
        counts=suite_counts(xml) if xml and xml.exists() else None
        result['suites'][name]={'exit_code':0 if ok else 1,'counts':counts}
        return ok and (not xml or bool(counts and counts['total'] and counts['passed'] and not counts['failed']))
    try:
        meta=json.loads((delivery/'SOURCE_REVISION.json').read_text(encoding='utf-8'));result['source_sha']=meta['source_sha'];result['runtime']=meta['runtime']
        work=Path(tempfile.mkdtemp(prefix='rf_st03_'));result['work_dir']=str(work);(work/'temp').mkdir()
        env.update(TEMP=str(work/'temp'),TMP=str(work/'temp'),TMPDIR=str(work/'temp'))
        # helper is rooted at the delivery, not the Python script directory.
        descriptor={**meta['runtime'],'path':str(delivery/meta['runtime']['path'])}
        root,inventory=unpack(work/'candidate',descriptor)
        if json.loads((root/'SOURCE_REVISION.json').read_text(encoding='utf-8'))['source_sha']!=meta['source_sha']:raise ValueError('Candidate source SHA mismatch')
        result['pre_manifest']='PASS';say(f'Поставка {meta["source_sha"][:7]}: {len(inventory)} SHA-256 PASS. Режим {args.mode.upper()}.')
        if args.verify_only:
            if args.mode=='v14-polish':
                descriptor=prepare_polish_runtime(root,inventory,delivery,logs,meta)
                result['runtime']=descriptor;result['resolved_lock_sha256']=descriptor['resolved_lock_sha256'];result['build_id']=descriptor['build_id']
                result['security_resolution']='FIXED_LOCK_FROM_WINDOWS_RECEIPT; NO_NPM_UPDATE'
            return_code=0
        else:
            result['status']='FAIL'
            if args.local_backend and (os.name=='nt' or args.mode not in ('fast','close','final-handoff')):raise RuntimeError('--local-backend is only the explicit non-Windows FAST subset')
            if not args.local_backend and (os.name!='nt' or platform.machine().lower() not in {'amd64','x86_64'} or struct.calcsize('P')!=8 or sys.version_info<(3,11)):
                raise RuntimeError('Windows x64 + Python >=3.11 required; use --local-backend for a partial Linux run.')
            frontend=root/'frontend';env['PYTHONPATH']=str(root/'src');node=None;npm=None
            if args.local_backend:
                python=Path(sys.executable);node=shutil.which('node');result['environment']='LOCAL_EXISTING_UNQUALIFIED';result['frontend_build']='NOT_RUN';result['vitest']='NOT_RUN';result['playwright']='NOT_RUN'
                run('python-freeze','Версии фактической локальной среды',[python,'-m','pip','freeze','--all'],root)
                if node: run('node-version','Версия локального Node (только чистые вычислительные тесты)',[node,'--version'],frontend)
            else:
                # Verify the exact pre-resolved candidate before any import can
                # create __pycache__ in the freshly extracted runtime.
                if args.mode=='v14-polish':
                    result['original_runtime']=result['runtime']
                    descriptor=prepare_polish_runtime(root,inventory,delivery,logs,meta)
                    result['runtime']=descriptor;result['resolved_lock_sha256']=descriptor['resolved_lock_sha256'];result['build_id']=descriptor['build_id']
                    result['security_resolution']='FIXED_LOCK_FROM_WINDOWS_RECEIPT; NO_NPM_UPDATE'
                # Use the distribution's own supported Node resolver and gate.
                sys.path.insert(0,str(root/'scripts'));from install_studio_windows import find_node_and_npm
                node,npm=find_node_and_npm(env)
                run('node-gate','Проверка поддерживаемой версии Node',[node,frontend/'scripts/check-node-version.mjs'],frontend,True)
                node_version=capture([node,'--version'],frontend,env).decode().strip();npm_version=capture([node,npm,'--version'],frontend,env).decode().strip()
                signature=runtime_signature(root,node_version,npm_version,node)
                result['environment_signature']=signature;env.update(PIP_REQUIRE_VIRTUALENV='1')
                if args.mode=='full':
                    # A genuinely fresh product installation (not the FAST cache).
                    result['cache']='BYPASSED_FULL';run('install-clean','Чистая установка и сборка',[sys.executable,root/'scripts/install_studio_windows.py'],root,True)
                    python=root/'.venv/Scripts/python.exe';env['PLAYWRIGHT_BROWSERS_PATH']=str(work/'browsers')
                    if (root/'install.log').exists():shutil.copy2(root/'install.log',logs/'install-native.log')
                else:
                    cache_base=Path(env.get('RUFLEX_CHECK_CACHE') or str(Path(env['LOCALAPPDATA'])/'RuFLEX'/'qa-cache-v1')).resolve();cache_base.mkdir(parents=True,exist_ok=True)
                    lock_path=cache_base/'active.lock'
                    try:fd=os.open(lock_path,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
                    except FileExistsError:raise RuntimeError(f'Another FAST check is active or interrupted: {lock_path}. Confirm all RuFLEX checks stopped before removing this lock.')
                    lock=lock_path;os.write(fd,str(os.getpid()).encode());os.close(fd)
                    key=fingerprint(signature);cache=cache_base/key[:24];cache.mkdir(exist_ok=True);marker_path=cache/'ready.json';venv=cache/'venv';cache_front=cache/'frontend';cache_front.mkdir(exist_ok=True)
                    python=venv/'Scripts/python.exe';cached_modules=cache_front/'node_modules';hidden=cached_modules/'.package-lock.json';env['PLAYWRIGHT_BROWSERS_PATH']=str(cache/'browsers')
                    def state():
                        if not python.is_file() or not hidden.is_file():raise ValueError('Cached dependency files missing')
                        return (hashlib.sha256(capture([python,'-m','pip','freeze','--all'],cache,env)).hexdigest(),
                                hashlib.sha256(capture([node,npm,'ls','--all','--json'],cache_front,env)).hexdigest(),sha(hidden))
                    reusable=False
                    if marker_path.exists():
                        try:reusable=cache_matches(json.loads(marker_path.read_text(encoding='utf-8')),signature,*state())
                        except (ValueError,OSError,subprocess.SubprocessError):reusable=False
                        if not reusable:raise RuntimeError(f'Cached dependency environment changed or is damaged. Do not use it. Move {cache} aside and retry FAST.')
                    if not reusable:
                        if args.require_reuse or args.mode in ('close','final-handoff','release-qa-close','release-qa-final-fix','release-qa-last-three'):
                            result['cache']='REUSE_REQUIRED_NOT_AVAILABLE'
                            raise RuntimeError('Compatible ready FAST cache not found; no dependencies installed. Use the same Python/Node/cache as the referenced Windows receipt.')
                        if venv.exists() or cached_modules.exists():raise RuntimeError(f'Incomplete cache {cache}; move this one incomplete cache directory aside, then retry.')
                        say('Подготовка постоянной среды: первая проверка для данного fingerprint. Следующие FAST будут переиспользовать её.')
                        run('venv','Создание постоянного Python venv',[sys.executable,'-m','venv',venv],root,True)
                        # Install only dependencies, never an editable checkout of an old revision.
                        run('pip-install','Установка Python-зависимостей один раз',[python,'-m','pip','install',*dependency_specs(root)],root,True)
                        for name in ('package.json','package-lock.json'):shutil.copy2(frontend/name,cache_front/name)
                        run('npm-ci','Установка npm по точному lock-файлу один раз',[node,npm,'ci','--no-audit'],cache_front,True)
                        f,t,h=state();marker_path.write_text(json.dumps({'signature':signature,'python_freeze_sha256':f,'npm_tree_sha256':t,'node_modules_lock_sha256':h},indent=2),encoding='utf-8')
                        result['cache']='CREATED'
                    else:
                        for name in ('package.json','package-lock.json'):
                            if sha(cache_front/name)!=sha(frontend/name):raise RuntimeError('Cached lock/manifest differs from verified candidate')
                        result['cache']='REUSED_VERIFIED';say('Постоянная среда: REUSED; pip install и npm ci пропущены.')
                        if args.mode in ('close','final-handoff'):
                            previous=meta.get('previous_windows_cache')
                            if not previous or key!=previous['cache_key'] or tuple(state())!=tuple(previous['state'][k] for k in ('python_freeze_sha256','npm_tree_sha256','node_modules_lock_sha256')):
                                raise RuntimeError('Existing cache does not match the referenced Windows receipt; no dependencies installed. Review the cache identity.')
                            result['previous_cache_identity']='PASS'
                    cache_python=python;before_state=state();before_freeze=before_state[0];result['cache_state_before']={'python_freeze_sha256':before_state[0],'npm_tree_sha256':before_state[1],'node_modules_lock_sha256':before_state[2]};result['cache_key']=key;result['cache_path']=str(cache);result['cache_marker']=json.loads(marker_path.read_text(encoding='utf-8'))
                    # Isolate mutable Vite/Playwright cache files from the dependency cache.
                    say('Копирование готовых node_modules в чистую рабочую папку, без сетевой установки.');shutil.copytree(cached_modules,frontend/'node_modules',ignore=shutil.ignore_patterns('.vite','.vite-temp','.cache'))
                    if args.mode!='release-qa-last-three':
                        run('build','Свежая TypeScript/Vite сборка текущего SHA',[node,npm,'run','build'],frontend,True)
                    else:result['frontend_build']='NOT_RUN_PRODUCT_IDENTICAL_TO_A85CA96'
                env.update(RUFLEX_PYTHON=str(python));run('pip-check','Проверка Python зависимостей',[python,'-m','pip','check'],root,True)
                run('python-freeze','Версии Python пакетов',[python,'-m','pip','freeze','--all'],root,True)
                run('npm-tree','Проверка npm дерева против lock-файла',[node,npm,'ls','--all','--json'],frontend,True)
                # Reject an old editable project silently taking precedence over the verified source.
                run('import-binding','Проверка импорта текущего SHA',[python,'-c',"import pathlib,ruflex,sys; p=pathlib.Path(ruflex.__file__).resolve(); print(p); assert p.is_relative_to(pathlib.Path(sys.argv[1]).resolve())",root/'src'],root,True)
            env['RUFLEX_PYTHON']=str(python)
            if args.local_backend:run('import-binding','Проверка импорта текущего SHA',[python,'-c',"import pathlib,ruflex,sys; p=pathlib.Path(ruflex.__file__).resolve(); print(p); assert p.is_relative_to(pathlib.Path(sys.argv[1]).resolve())",root/'src'],root,True)
            if args.mode=='final-handoff':
                result['scope']='Only 13 previous RU failures: one complete pilot, then 12 if pilot passes; no FULL or previous successful suites'
                result['browser_required']={phase:sorted(names) for phase,names in FINAL_NAMES.items()}
                if args.local_backend:
                    # Runner contract and trace/selector regression only. No product/browser acceptance.
                    xml=logs/'handoff-contracts.xml'
                    ok=suite('handoff-contracts','New sequential gate and selector regression',[python,'-m','pytest','-q','-s','tests/test_final_handoff.py','--junitxml='+str(xml)],root,xml)
                    counts=result['suites']['handoff-contracts']['counts'];ok=ok and bool(counts and not counts['skipped'])
                    for phase in FINAL_NAMES:result['suites']['browser-ru-'+phase]={'status':'NOT_RUN','reason':'Native Windows cache and Playwright unavailable','expected_names':sorted(FINAL_NAMES[phase])}
                    result['status']='PARTIAL_LOCAL_PASS' if ok else 'FAIL_OR_REVIEW_REQUIRED'
                else:
                    cli=frontend/'node_modules/@playwright/test/cli.js'
                    browser=Path(capture([node,'-e',"console.log(require('playwright').chromium.executablePath())"],frontend,env).decode().strip())
                    if not cli.is_file() or not browser.is_file():raise RuntimeError('Exact Playwright/Chromium missing from existing cache. No installation attempted.')
                    env['PLAYWRIGHT_CHROMIUM_EXECUTABLE']=str(browser);result['chromium_executable']=str(browser);result['chromium_reused']='PASS'
                    ok=run_final_handoff_browser(suite,result,env,logs,node,cli,frontend)
                    result['windows']='FINAL_HANDOFF_EXECUTED';result['status']='PASS' if ok else 'FAIL_OR_REVIEW_REQUIRED'
            elif args.mode=='release-qa-last-three':
                result['scope']='Exactly PRODUCT-EVIDENCE, Compact Studio and dark/offline; no other suites, no FULL'
                env['RUFLEX_QA_SERVER_LOGS']='1'
                cli=frontend/'node_modules/@playwright/test/cli.js'
                browser=Path(capture([node,'-e',"console.log(require('playwright').chromium.executablePath())"],frontend,env).decode().strip())
                if not cli.is_file() or not browser.is_file():raise RuntimeError('Exact Playwright/Chromium missing from existing cache; no installation attempted.')
                env['PLAYWRIGHT_CHROMIUM_EXECUTABLE']=str(browser);result['chromium_executable']=str(browser);result['chromium_reused']='PASS'
                ok=run_release_qa_browser(suite,result,env,logs,node,cli,frontend,RELEASE_LAST_GROUPS)
                result['windows']='RELEASE_QA_LAST_THREE_EXECUTED';result['status']='PASS' if ok else 'FAIL_OR_REVIEW_REQUIRED'
            elif args.mode in ('release-qa-close','release-qa-final-fix'):
                final_fix=args.mode=='release-qa-final-fix'
                result['scope']='Exactly 8 prior FAIL + 2 prior NOT_RUN browser cases, including 1 native reopen; affected QA and recovery tests only; no FULL' if final_fix else '43 prior browser failures + 1 native reopen + affected Node/QA tests; no FULL'
                result['native_required']=[RELEASE_NATIVE_CASE]
                env['RUFLEX_QA_SERVER_LOGS']='1'
                xml=logs/'runner-contracts.xml'
                ok=suite('runner-contracts','QA runner and exact gate tests',[python,'-m','pytest','-q','-s','tests/test_check_delivery.py','--junitxml='+str(xml)],root,xml)
                counts=result['suites']['runner-contracts']['counts'];ok=ok and bool(counts and not counts['skipped'])
                unit_xml=logs/'vitest.xml'
                if final_fix:
                    ok=suite('vitest','Exact saved explanation recovery and duplicate-write guards',[node,frontend/'node_modules/vitest/vitest.mjs','run','src/features/evidence/EvidenceWorkspace.test.tsx','--reporter=default','--reporter=junit','--outputFile='+str(unit_xml)],frontend,unit_xml) and ok
                else:
                    ok=suite('frontend-node','Affected rule/plot Node test file',[node,*(['--experimental-strip-types'] if capture([node,'--version'],frontend,env).decode().strip().startswith('v22.') else []),'--test','tests/result-plots.test.mjs'],frontend) and ok
                    ok=suite('vitest','Existing Sigmoid formula and rule export unit tests',[node,frontend/'node_modules/vitest/vitest.mjs','run','src/features/training/sigmoidMembership.test.ts','--reporter=default','--reporter=junit','--outputFile='+str(unit_xml)],frontend,unit_xml) and ok
                counts=result['suites']['vitest']['counts'];ok=ok and bool(counts and not counts['skipped'])
                cli=frontend/'node_modules/@playwright/test/cli.js'
                browser=Path(capture([node,'-e',"console.log(require('playwright').chromium.executablePath())"],frontend,env).decode().strip())
                if not cli.is_file() or not browser.is_file():raise RuntimeError('Exact Playwright/Chromium missing from existing cache; no installation attempted.')
                env['PLAYWRIGHT_CHROMIUM_EXECUTABLE']=str(browser);result['chromium_executable']=str(browser);result['chromium_reused']='PASS'
                ok=run_release_qa_browser(suite,result,env,logs,node,cli,frontend,RELEASE_FINAL_GROUPS if final_fix else None) and ok
                native_dir=work/'native-close-targeted'
                # This existing fixture preparation copies a frozen synthetic project;
                # does not fit any model or evaluate TEST. No native main rerun needed.
                native_ok=run('native-fixture-close','Prepare previously frozen synthetic Research fixture',[python,root/'scripts/check_native_fixtures.py',native_dir,'close'],root)
                name='native-close-positive-reopen'
                if native_ok:
                    env.update(RUFLEX_PR01_AUTO_DIR=str(native_dir),VITE_RUFLEX_UI_LANG='ru',RUFLEX_RESTORE_CHECK='0',RUFLEX_PR01_AUTO_PHASE='reopen')
                    xml=native_dir/'playwright-reopen.xml'
                    try:
                        with native_start(root,env,logs/(name+'-start.log')):
                            passed=suite(name,'Native START: exact saved positive Research reopen',[node,cli,'test','--config=playwright.close.config.ts','--grep',RELEASE_NATIVE_CASE[1]+'$','--retries=0','--update-snapshots=none'],frontend,xml)
                        native_ok=passed and release_case_gate(result['suites'][name]['counts'],[RELEASE_NATIVE_CASE])
                        result['suites'][name].update(required_case_gate='PASS' if native_ok else 'FAIL',expected_cases=[RELEASE_NATIVE_CASE])
                    except Exception:
                        native_ok=False;(logs/(name+'-error.log')).write_text(traceback.format_exc(),encoding='utf-8')
                    for artifact in native_dir.iterdir():
                        if artifact.name not in ('projects','fixture-before'):
                            dest=logs/'native-close-targeted'/artifact.name;dest.parent.mkdir(parents=True,exist_ok=True)
                            if artifact.is_dir():shutil.copytree(artifact,dest,dirs_exist_ok=True)
                            elif artifact.is_file():shutil.copy2(artifact,dest)
                else:result['suites'][name]={'status':'NOT_RUN','reason':'Frozen fixture preparation failed'}
                result['start_qualification']='TARGETED_PASS' if native_ok else 'FAIL_OR_REVIEW_REQUIRED';ok=ok and native_ok
                result['windows']='RELEASE_QA_FINAL_FIX_EXECUTED' if final_fix else 'RELEASE_QA_CLOSE_EXECUTED';result['status']='PASS' if ok else 'FAIL_OR_REVIEW_REQUIRED'
            elif args.mode=='v14-polish':
                result.update(scope='Targeted continuation of 0bbe65e FULL; 10 previous browser failures + compact footer and dark accessibility control; all frontend unit tests/build/Storybook/security; no backend/native FULL rerun', previous_full_sha='0bbe65e75793de2b37ea2126461dbae67cd30046', visual_reference_status='PENDING_OWNER_REVIEW; legacy strict pixel comparison not executed in this mode', backend='NOT_RERUN_UNCHANGED_SOURCE', native='NOT_RERUN_UNCHANGED_SOURCE')
                ok=suite('frontend-node','Node regression',[node,*(['--experimental-strip-types'] if node_version.startswith('v22.') else []),'--test',*NODE_TESTS],frontend)
                xml=logs/'vitest.xml';ok=suite('vitest','All frontend unit tests',[node,frontend/'node_modules/vitest/vitest.mjs','run','--reporter=default','--reporter=junit','--outputFile='+str(xml)],frontend,xml) and ok
                counts=result['suites']['vitest']['counts'];ok=ok and bool(counts and not counts['skipped'])
                ok=run('storybook','Storybook after dependency update',[node,npm,'run','build-storybook'],frontend) and ok
                audit={};audit_codes={}
                for name,extra in [('all',[]),('production',['--omit=dev'])]:
                    audit_codes[name]=run('npm-audit-'+name,'npm audit '+name,[node,npm,'audit','--json','--fetch-retries=1','--fetch-timeout=30000',*extra],frontend)
                    try: audit[name]=json.loads((logs/('npm-audit-'+name+'.log')).read_text(encoding='utf-8'))['vulnerabilities']
                    except (KeyError,ValueError,OSError): audit[name]=None
                result['npm_audit_gate']='PASS' if all(audit_codes.values()) and audit['all']=={} and audit['production']=={} else 'FAIL_OR_REVIEW_REQUIRED'
                ok=ok and result['npm_audit_gate']=='PASS'
                cli=frontend/'node_modules/@playwright/test/cli.js'
                browser=Path(capture([node,'-e',"console.log(require('playwright').chromium.executablePath())"],frontend,env).decode().strip())
                if not browser.is_file(): run('browser-install','Install exact Chromium if missing',[node,cli,'install','chromium'],frontend,True)
                if not browser.is_file():raise RuntimeError('Required Chromium executable unavailable')
                env['PLAYWRIGHT_CHROMIUM_EXECUTABLE']=str(browser);result['chromium_executable']=str(browser)
                result['browser_required']={lang:POLISH_CASES[lang] for lang in POLISH_CASES}
                import re
                for lang,cases in POLISH_CASES.items():
                    env.update(VITE_RUFLEX_UI_LANG=lang,RUFLEX_MINT_OWNER_REVIEW='1')
                    name='browser-'+lang;xml=logs/(name+'.xml')
                    specs=sorted({'e2e/'+file for file,_ in cases})
                    # Playwright joins titles with spaces; JUnit uses the › separator.
                    grep='|'.join(re.sub(r'([.\\^$*+?{}\[\]\\|()])',r'\\\1',title.split(' › ')[-1])+'$' for _,title in cases)
                    passed=suite(name,'Targeted browser routes '+lang,[node,cli,'test',*specs,'--grep',grep,'--config=playwright.config.ts','--reporter=line,junit','--trace','retain-on-failure','--retries=0','--workers=1','--output='+str(logs/name)],frontend,xml)
                    counts=result['suites'][name]['counts'];gate=polish_case_gate(counts,lang)
                    result['suites'][name]['required_case_gate']='PASS' if gate else 'FAIL';ok=ok and passed and gate
                env.pop('RUFLEX_MINT_OWNER_REVIEW',None)
                # Review evidence only; missing frames are recorded, never fabricated.
                gallery=logs/'POLISH_SCREENSHOTS';gallery.mkdir()
                requested=('light-shell-1440x900.png','minimum-collapsed-focus.png','dark-shell-1440x900.png','offline-error.png','compact-studio-920.png','compact-studio-640.png','studio-russian-920.png','compact-data-640-light.png','compact-data-640-dark.png')
                frames=[];missing=[]
                for filename in requested:
                    matches=[p for lang in POLISH_CASES for p in (logs/('browser-'+lang)).rglob(filename) if p.is_file()]
                    if len(matches)!=1:missing.append(filename);continue
                    shutil.copy2(matches[0],gallery/filename);frames.append({'name':filename,'sha256':sha(gallery/filename)})
                result['visual_review']={'status':'PENDING_OWNER_REVIEW','expected':list(requested),'captured':frames,'missing_or_ambiguous':missing,'legacy_baselines':'UNCHANGED','build_id':result['build_id']}
                (gallery/'SCREENSHOTS.json').write_text(json.dumps(result['visual_review'],indent=2),encoding='utf-8')
                result['windows']='TARGETED_POLISH_EXECUTED';result['status']='PASS' if ok else 'FAIL_OR_REVIEW_REQUIRED';result['qualification']='TARGETED_TECH_PASS_VISUAL_PENDING' if ok else 'NOT_ACCEPTED'
            elif args.mode=='close':
                backend_xml=logs/'backend.xml'
                ok=suite('backend','New history API and runner contracts',[python,'-m','pytest','-q','-s',*BACKEND_CLOSE,'--junitxml='+str(backend_xml)],root,backend_xml)
                counts=result['suites']['backend']['counts'];ok=ok and bool(counts and not counts['skipped'])
                if node:
                    ok=suite('frontend-node','Saved-history identity tests',[node,*(['--experimental-strip-types'] if capture([node,'--version'],frontend,env).decode().strip().startswith('v22.') else []),'--test',*NODE_CLOSE],frontend) and ok
                else:result['suites']['frontend-node']={'status':'NOT_RUN'};ok=False
                if args.local_backend:
                    result['status']='PARTIAL_LOCAL_PASS' if ok else 'FAIL_OR_REVIEW_REQUIRED'
                    result['browser_required']={lang:sorted(names) for lang,names in CLOSE_NAMES.items()}
                else:
                    unit_xml=logs/'vitest.xml'
                    ok=suite('vitest','ProjectExplorer history component',[node,frontend/'node_modules/vitest/vitest.mjs','run',*UNIT_CLOSE,'--reporter=default','--reporter=junit','--outputFile='+str(unit_xml)],frontend,unit_xml) and ok
                    counts=result['suites']['vitest']['counts'];ok=ok and bool(counts and not counts['skipped'])
                    cli=frontend/'node_modules/@playwright/test/cli.js'
                    browser=Path(capture([node,'-e',"console.log(require('playwright').chromium.executablePath())"],frontend,env).decode().strip())
                    if not browser.is_file():raise RuntimeError('Exact Chromium missing from existing cache. No install attempted in CLOSE mode.')
                    env['PLAYWRIGHT_CHROMIUM_EXECUTABLE']=str(browser);result['chromium_executable']=str(browser);result['chromium_reused']='PASS'
                    for lang in ('ru','en'):
                        name='browser-'+lang;xml=logs/(name+'.xml');output=logs/name
                        env.update(VITE_RUFLEX_UI_LANG=lang)
                        passed=suite(name,'Previously failed 14 RU routes' if lang=='ru' else 'EN history control',[node,cli,'test','e2e/model-user-matrix.spec.ts','--grep',CLOSE_GREP[lang],'--config=playwright.config.ts','--reporter=line,junit','--trace','on','--output='+str(output)],frontend,xml)
                        counts=result['suites'][name]['counts'];gate=close_case_gate(counts,lang)
                        result['suites'][name]['required_case_gate']='PASS' if gate else 'FAIL'
                        result['suites'][name]['expected_names']=sorted(CLOSE_NAMES[lang]);ok=ok and passed and gate
                    result['windows']='CLOSE_EXECUTED';result['status']='PASS' if ok else 'FAIL_OR_REVIEW_REQUIRED'
                    result['scope']='14 previous RU failures + 1 EN history control; not full qualification'
            else:
                backend_xml=logs/'backend.xml';ok=suite('backend','Адресные backend-тесты' if args.mode=='fast' else 'Полная backend-регрессия',[python,'-m','pytest','-q','-s',*(BACKEND_FAST if args.mode=='fast' else []),'--junitxml='+str(backend_xml)],root,backend_xml)
                if node:ok=suite('frontend-node','Чистые Node-тесты аналитики, API и правил',[node,*(['--experimental-strip-types'] if capture([node,'--version'],frontend,env).decode().strip().startswith('v22.') else []),'--test',*NODE_TESTS],frontend) and ok
                else:result['suites']['frontend-node']={'status':'NOT_RUN'};ok=False
                if not args.local_backend:
                    backend_counts=result['suites']['backend']['counts'];ok=ok and bool(backend_counts and not backend_counts['skipped'])
                    unit_xml=logs/'vitest.xml';ok=suite('vitest','Vitest',[node,frontend/'node_modules/vitest/vitest.mjs','run',*(UNIT_FAST if args.mode=='fast' else []),'--reporter=default','--reporter=junit','--outputFile='+str(unit_xml)],frontend,unit_xml) and ok
                    unit_counts=result['suites']['vitest']['counts'];ok=ok and bool(unit_counts and not unit_counts['skipped'])
                    if args.mode=='full':
                        ok=run('storybook','Полная сборка Storybook',[node,npm,'run','build-storybook'],frontend) and ok
                        audit={};audit_codes={}
                        # Preserve evidence of the transitive package even if absent.
                        run('npm-explain-glob','Dependency provenance: npm explain glob',[node,npm,'explain','glob','--json'],frontend)
                        for name,extra in [('all',[]),('production',['--omit=dev'])]:
                            audit_codes[name]=run('npm-audit-'+name,'npm audit '+name,[node,npm,'audit','--json','--fetch-retries=1','--fetch-timeout=30000',*extra],frontend)
                            try:audit[name]=json.loads((logs/('npm-audit-'+name+'.log')).read_text(encoding='utf-8'))['vulnerabilities']
                            except (KeyError,ValueError,OSError):audit[name]=None
                        # V1.4 SEC-01: no previously accepted dev-only exception.
                        result['npm_audit_gate']='PASS' if all(audit_codes.values()) and audit['all']=={} and audit['production']=={} else 'FAIL_OR_REVIEW_REQUIRED'
                        ok=ok and result['npm_audit_gate']=='PASS'
                    cli=frontend/'node_modules/@playwright/test/cli.js'
                    # Playwright selects the exact installed browser required by its version;
                    # do not select the newest directory by lexicographic ordering.
                    browser=Path(capture([node,'-e',"console.log(require('playwright').chromium.executablePath())"],frontend,env).decode().strip())
                    if not browser.is_file():run('browser-install','Установка Chromium (только отсутствующая точная версия)',[node,cli,'install','chromium'],frontend,True)
                    else:say('Chromium: уже установлен в совместимом кэше, загрузка пропущена.')
                    if not browser.is_file():raise RuntimeError('Required Chromium executable unavailable')
                    env['PLAYWRIGHT_CHROMIUM_EXECUTABLE']=str(browser);result['chromium_executable']=str(browser)
                    if args.mode=='full':
                        gallery=logs/'SCREENSHOTS_20';gallery.mkdir()
                        env.update(VITE_RUFLEX_UI_LANG='ru',RUFLEX_MINT_SCREENSHOTS=str(gallery))
                        try:
                            xml=logs/'mint-visual-capture.xml'
                            passed=suite('mint-visual-capture','20 новых снимков реального Studio',[node,cli,'test','--config=playwright.mint.config.ts','--reporter=line,junit','--output='+str(logs/'mint-capture-diagnostics')],frontend,xml)
                            counts=result['suites']['mint-visual-capture']['counts']
                            capture_ok=bool(passed and counts and counts['total']==4 and counts['passed']==4)
                        except Exception:
                            capture_ok=False
                            (logs/'mint-capture-error.log').write_text(traceback.format_exc(),encoding='utf-8')
                        finally:
                            env.pop('RUFLEX_MINT_SCREENSHOTS',None)
                        result['mint_visual']=mint_screenshot_receipt(gallery)
                        result['mint_visual'].update(test_pass=capture_ok,source_sha=meta['source_sha'],origin='actual Studio Playwright, disposable project, no reference images')
                        (gallery/'SCREENSHOTS.json').write_text(json.dumps(result['mint_visual'],ensure_ascii=False,indent=2),encoding='utf-8')
                        ok=ok and capture_ok and result['mint_visual']['status']=='CAPTURED_PENDING_OWNER_REVIEW'
                    for lang,specs in [('en',BROWSER_FAST if args.mode=='fast' else []),('ru',BROWSER_FAST_RU if args.mode=='fast' else BROWSER_FULL_RU)]:
                        name='browser-'+lang;xml=logs/(name+'.xml');output=logs/name;env.update(VITE_RUFLEX_UI_LANG=lang)
                        passed=suite(name,'Реальные пользовательские маршруты '+lang,[node,cli,'test',*specs,'--config=playwright.config.ts','--reporter=line,junit','--trace','retain-on-failure','--output='+str(output)],frontend,xml)
                        counts=result['suites'][name]['counts'];new_cases=[c for c in (counts or {}).get('cases',[]) if 'TRAIN statistics and historical' in (c['name'] or '')]
                        result['suites'][name]['historical_cases']=new_cases
                        gate=browser_case_gate(counts,lang,args.mode);result['suites'][name]['required_case_gate']='PASS' if gate else 'FAIL';ok=ok and passed and gate and len(new_cases)==2 and all(c['status']=='PASS' for c in new_cases)
                    reconciled=locale_skip_reconciliation(result['suites']['browser-en']['counts'],result['suites']['browser-ru']['counts']);result['locale_skip_reconciliation']='PASS' if reconciled else 'FAIL';ok=ok and reconciled
                    win=[c for c in result['suites']['backend']['counts']['cases'] if 'windows' in c['name'].lower() and 'handle' in c['name'].lower()] if result['suites']['backend']['counts'] else []
                    result['windows_handle_gate']='PASS' if win and all(c['status']=='PASS' for c in win) else 'FAIL_OR_NOT_RUN';ok=ok and result['windows_handle_gate']=='PASS'
                    result['windows']='FAST_EXECUTED' if args.mode=='fast' else 'FULL_EXECUTED'
                    if args.mode=='full':
                        native_ok=True
                        for kind,total_main,total_reopen,config in [('close',1,6,'close'),('parity',2,1,'parity'),('restore',2,1,'restore')]:
                            native_dir=work/('native-'+kind)
                            if not run('native-fixture-'+kind,'Подготовка синтетической fixture '+kind,[python,root/'scripts/check_native_fixtures.py',native_dir,kind],root):
                                native_ok=False;continue
                            env.update(RUFLEX_PR01_AUTO_DIR=str(native_dir),VITE_RUFLEX_UI_LANG='ru',RUFLEX_RESTORE_CHECK='1' if kind=='restore' else '0')
                            for phase,count in [('main',total_main),('reopen',total_reopen)]:
                                env['RUFLEX_PR01_AUTO_PHASE']=phase
                                name=f'native-{kind}-{phase}';xml=native_dir/f'playwright-{phase}.xml'
                                try:
                                    with native_start(root,env,logs/(name+'-start.log')):
                                        passed=suite(name,'Нативный START '+kind+' / '+phase,[node,cli,'test','--config=playwright.'+config+'.config.ts','--grep',phase+':'],frontend,xml)
                                    counts=result['suites'][name]['counts'];native_ok=native_ok and passed and counts['total']==count and counts['passed']==count
                                except Exception as exc:
                                    native_ok=False;(logs/(name+'-error.log')).write_text(traceback.format_exc(),encoding='utf-8');say(str(exc))
                            if kind=='restore' and (native_dir/'evidence/research-final.json').exists():
                                native_ok=run('native-restore-independent','Независимая проверка сохранённого синтетического результата',[python,root/'scripts/final_restore_fixture.py','--verify',native_dir/'projects/restore-matrix',native_dir/'evidence'],root) and native_ok
                            # Preserve evidence and reports, not the synthetic project trees.
                            for artifact in native_dir.iterdir():
                                if artifact.name not in ('projects','fixture-before'):
                                    dest=logs/('native-'+kind)/artifact.name;dest.parent.mkdir(parents=True,exist_ok=True)
                                    if artifact.is_dir():shutil.copytree(artifact,dest,dirs_exist_ok=True)
                                    elif artifact.is_file():shutil.copy2(artifact,dest)
                        result['start_qualification']='PASS' if native_ok else 'FAIL_OR_REVIEW_REQUIRED';ok=ok and native_ok
                    result['status']='PASS' if ok else 'FAIL_OR_REVIEW_REQUIRED'
                else:result['status']='PARTIAL_LOCAL_PASS' if ok else 'FAIL_OR_REVIEW_REQUIRED'
            return_code=0 if result['status']=='PASS' else 2 if result['status']=='PARTIAL_LOCAL_PASS' else 1
    except (Exception,KeyboardInterrupt) as exc:
        result['status']='FAIL_OR_REVIEW_REQUIRED';result['error']=str(exc);(logs/'exception.log').write_text(traceback.format_exc(),encoding='utf-8');say('ОШИБКА: '+str(exc));return_code=1
    finally:
        if root is not None and inventory is not None:
            try:
                if verify(root)!=inventory:raise ValueError('Source inventory changed')
                result['post_manifest']='PASS'
            except Exception as exc:result['post_manifest']='FAIL';result['status']='FAIL_OR_REVIEW_REQUIRED';result['integrity_error']=str(exc);return_code=1
        if cache_python is not None and before_freeze is not None:
            try:
                after=hashlib.sha256(capture([cache_python,'-m','pip','freeze','--all'],root,env)).hexdigest();result['cache_python_unchanged']=after==before_freeze
                if after!=before_freeze:raise RuntimeError('Cached Python environment changed during checks')
                after_state=state();result['cache_state_after']={'python_freeze_sha256':after_state[0],'npm_tree_sha256':after_state[1],'node_modules_lock_sha256':after_state[2]}
                result['cache_environment_unchanged']=after_state==before_state
                if after_state!=before_state:raise RuntimeError('Cached dependency environment changed during checks')
            except Exception as exc:result['status']='FAIL_OR_REVIEW_REQUIRED';result['cache_error']=str(exc);return_code=1
        if lock is not None:lock.unlink(missing_ok=True)
        if args.mode=='v14-polish' and result['status'] not in ('PASS','NOT_RUN'): result['qualification']='NOT_ACCEPTED'
        result['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();result['elapsed_seconds']=round(time.monotonic()-started,3)
        (logs/'receipt.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
        archive=shutil.make_archive(str(logs),'zip',logs);say(f'ИТОГ: {result["status"]} | {elapsed(started)}');say('Отправьте оркестратору: '+archive)
        gallery=logs/'SCREENSHOTS_20'
        if gallery.is_dir():
            gallery_zip=shutil.make_archive(str(receipt_dir/('MINT_SCREENSHOTS_'+stamp)),'zip',gallery)
            say('Снимки Mint Studio для владельца: '+gallery_zip)
        polish_gallery=logs/'POLISH_SCREENSHOTS'
        if polish_gallery.is_dir():
            gallery_zip=shutil.make_archive(str(receipt_dir/('POLISH_SCREENSHOTS_'+stamp)),'zip',polish_gallery)
            say('New frames for owner review: '+gallery_zip)
        # Keep exact fresh work and raw logs for diagnosis. Persistent deps are
        # separate; no prior user install or user project is touched.
    return return_code

if __name__=='__main__':raise SystemExit(main())
