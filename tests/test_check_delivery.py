"""Pure QA-runner contract tests: no Windows installation or external network."""
import hashlib
import importlib.util
from pathlib import Path
import zipfile
import pytest

spec = importlib.util.spec_from_file_location('delivery_check', Path(__file__).resolve().parents[1] / 'scripts/check_delivery.py')
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def test_dependency_key_ignores_source_but_not_lock_or_versions(tmp_path):
    (tmp_path/'frontend').mkdir()
    (tmp_path/'pyproject.toml').write_text('a=1')
    (tmp_path/'frontend/package.json').write_text('{}')
    lock = tmp_path/'frontend/package-lock.json'
    lock.write_text('{"lockfileVersion":3}')
    original = check.runtime_signature(tmp_path,'v22.22.2','10.9.1','node.exe')
    (tmp_path/'source.py').write_text('changed source')
    assert original == check.runtime_signature(tmp_path,'v22.22.2','10.9.1','node.exe')
    assert original != check.runtime_signature(tmp_path,'v24.15.0','10.9.1','node.exe')
    lock.write_text('{"lockfileVersion":3,"changed":true}')
    assert check.fingerprint(original) != check.fingerprint(check.runtime_signature(tmp_path,'v22.22.2','10.9.1','node.exe'))


def test_cache_rejects_changed_signature_or_state():
    signature={'python':'3.13','node':'22','lockfiles':{'frontend/package-lock.json':'a'}}
    marker={'signature':signature,'python_freeze_sha256':'f','npm_tree_sha256':'t','node_modules_lock_sha256':'h'}
    assert check.cache_matches(marker,signature,'f','t','h')
    for state in [('bad','t','h'),('f','bad','h'),('f','t','bad')]:
        assert not check.cache_matches(marker,signature,*state)
    assert not check.cache_matches(marker,{**signature,'node':'24'},'f','t','h')


def make_zip(tmp_path, *, extra=False, tamper=False, unsafe=False):
    archive = tmp_path/'candidate.zip'
    data=b'candidate source\n'
    manifest=hashlib.sha256(data).hexdigest()+'  source.py\n'
    with zipfile.ZipFile(archive,'w') as z:
        z.writestr('RuFLEX_FINAL/source.py',b'wrong' if tamper else data)
        z.writestr('RuFLEX_FINAL/MANIFEST.sha256',manifest)
        if extra:z.writestr('RuFLEX_FINAL/untracked.py','unexpected')
        if unsafe:z.writestr('RuFLEX_FINAL/../escape.py','unexpected')
    return {'path':str(archive),'sha256':check.sha(archive),'manifest_count':1,'manifest_sha256':hashlib.sha256(manifest.encode()).hexdigest()}


def test_verified_unpack_and_post_hash(tmp_path):
    root, inventory=check.unpack(tmp_path/'work',make_zip(tmp_path))
    assert check.verify(root)==inventory
    (root/'source.py').write_text('changed')
    with pytest.raises(ValueError,match='hash mismatch'):check.verify(root)


@pytest.mark.parametrize('option', ['extra','tamper','unsafe'])
def test_unpack_refuses_bad_inventory(tmp_path,option):
    with pytest.raises(ValueError):check.unpack(tmp_path/'work',make_zip(tmp_path,**{option:True}))


def test_dependency_specs_do_not_install_old_project():
    root=Path(__file__).resolve().parents[1]
    deps=check.dependency_specs(root)
    assert any(x.startswith('torch>=') for x in deps)
    assert any(x.startswith('pytest>=') for x in deps)
    assert any(x.startswith('uvicorn>=') for x in deps)
    assert all(not x.startswith(('-e','ruflex','ruanfis')) for x in deps)


def test_locale_specific_hydration_gate_and_skip_reason(tmp_path):
    xml=tmp_path/'browser.xml'
    xml.write_text('''<testsuites><testsuite><testcase classname="dataset-file-hydration.spec.ts" name="a"><properties><property name="skip" value="Run with VITE_RUFLEX_UI_LANG=ru"/></properties><skipped/></testcase><testcase classname="analysis-calibration-threshold.spec.ts" name="PRODUCT-04 persists"/></testsuite></testsuites>''')
    en=check.suite_counts(xml)
    assert en['cases'][0]['reason']=='Run with VITE_RUFLEX_UI_LANG=ru'
    assert not check.browser_case_gate(en,'en','fast')
    assert check.browser_case_gate(en,'en','full')
    assert not check.browser_case_gate(en,'ru','fast')
    ru={'failed':0,'cases':[{'class':'dataset-file-hydration.spec.ts','name':n,'status':'PASS','reason':None} for n in ('a','b','c')]}
    assert check.browser_case_gate(ru,'ru','fast')
    assert check.locale_skip_reconciliation(en,ru)
    ru['cases'][0]['status']='SKIP'
    assert not check.browser_case_gate(ru,'ru','fast')
    assert not check.locale_skip_reconciliation(en,ru)


def test_fast_runs_hydration_only_in_russian_and_xai_regression():
    assert 'e2e/dataset-file-hydration.spec.ts' not in check.BROWSER_FAST
    assert 'e2e/dataset-file-hydration.spec.ts' in check.BROWSER_FAST_RU
    assert 'e2e/dataset-file-hydration.spec.ts' in check.BROWSER_FULL_RU
    assert 'tests/test_xai_frozen_background.py' in check.BACKEND_FAST
    assert 'e2e/evidence-hydration.spec.ts' in check.BROWSER_FAST
    assert 'e2e/evidence-occlusion.spec.ts' in check.BROWSER_FAST


def test_close_gate_requires_exact_fourteen_ru_and_one_en_without_skips():
    for lang, expected in [('ru',14),('en',1)]:
        names=check.CLOSE_NAMES[lang]
        assert len(names)==expected
        records=[{'class':'model-user-matrix.spec.ts','name':name,'status':'PASS','reason':None} for name in names]
        counts={'failed':0,'skipped':0,'total':len(records),'passed':len(records),'cases':records}
        assert check.close_case_gate(counts,lang)
        assert not check.close_case_gate({**counts,'cases':records[:-1]},lang)
        assert not check.close_case_gate({**counts,'cases':records+[records[0]]},lang)
        assert not check.close_case_gate({**counts,'skipped':1},lang)
        assert not check.close_case_gate({**counts,'failed':1},lang)
        wrong=[{**records[0],'name':'unrelated'},*records[1:]]
        assert not check.close_case_gate({**counts,'cases':wrong},lang)
    assert check.CLOSE_NAMES['en']=={check.CLOSE_HISTORY}
    assert 'three-row schema example' not in check.CLOSE_GREP['ru']


def test_junit_destinations_do_not_overwrite_previous_locale(tmp_path):
    ru=tmp_path/'browser-ru.xml';native=tmp_path/'native-close'/'playwright-reopen.xml'
    env={'PLAYWRIGHT_JUNIT_OUTPUT_FILE':str(ru),'PLAYWRIGHT_JUNIT_OUTPUT_DIR':'old','PLAYWRIGHT_JUNIT_OUTPUT_NAME':'old.xml','UNRELATED':'kept'}
    original=env.copy()
    with check.junit_destination(env,ru):
        assert env['PLAYWRIGHT_JUNIT_OUTPUT_FILE']==str(ru.resolve())
        assert not any(k in env for k in ('PLAYWRIGHT_JUNIT_OUTPUT_DIR','PLAYWRIGHT_JUNIT_OUTPUT_NAME'))
        Path(env['PLAYWRIGHT_JUNIT_OUTPUT_FILE']).write_text('ru report')
    with check.junit_destination(env,native):
        assert env['PLAYWRIGHT_JUNIT_OUTPUT_FILE']==str(native.resolve())
        Path(env['PLAYWRIGHT_JUNIT_OUTPUT_FILE']).write_text('native report')
    assert ru.read_text()=='ru report' and native.read_text()=='native report'
    assert env==original
    with pytest.raises(ValueError,match='already exists'):
        with check.junit_destination(env,ru): pass
    assert env==original
    with check.junit_destination(env,None):
        assert env=={'UNRELATED':'kept'}
    assert env==original


def test_release_exact_scope_and_gate():
    required=[(lang,spec,name) for _,lang,cases in check.RELEASE_QA_GROUPS for spec,name in cases]
    assert len(required)==len(set(required))==43
    assert sum(lang=='en' for lang,*_ in required)==39
    assert sum(lang=='ru' for lang,*_ in required)==4
    assert check.RELEASE_NATIVE_CASE==('pr01-close.spec.ts','CLOSE reopen: saved positive Research')
    for _,_,expected in check.RELEASE_QA_GROUPS:
        records=[{'class':spec,'name':name,'status':'PASS','reason':None} for spec,name in expected]
        counts={'failed':0,'skipped':0,'total':len(records),'passed':len(records),'cases':records}
        assert check.release_case_gate(counts,expected)
        assert not check.release_case_gate({**counts,'cases':records[:-1]},expected)
        assert not check.release_case_gate({**counts,'skipped':1},expected)
        assert not check.release_case_gate({**counts,'failed':1},expected)
        assert not check.release_case_gate({**counts,'cases':[dict(records[0],name='wrong'),*records[1:]]},expected)
        assert not check.release_case_gate(None,expected)


def test_release_group_pilot_precedes_remaining_and_fail_stops_only_its_group(tmp_path,monkeypatch):
    groups=(('group-a','en',(('a.spec.ts','pilot A'),('a.spec.ts','rest A'))),('group-b','ru',(('b.spec.ts','pilot B'),('b.spec.ts','rest B'))))
    monkeypatch.setattr(check,'RELEASE_QA_GROUPS',groups)
    result={'suites':{}};env={};calls=[]
    cases_by_step={'release-en-group-a-pilot':groups[0][2][:1], 'release-ru-group-b-pilot':groups[1][2][:1], 'release-ru-group-b-remaining':groups[1][2][1:]}
    def suite(name,description,command,cwd,xml):
        calls.append(name)
        assert env['VITE_RUFLEX_UI_LANG']==('en' if name.startswith('release-en-') else 'ru')
        assert '--retries=0' in command and '--update-snapshots=none' in command
        expected=cases_by_step[name];failed=name=='release-en-group-a-pilot'
        result['suites'][name]={'counts':{'failed':int(failed),'skipped':0,'total':len(expected),'passed':0 if failed else len(expected),'cases':[{'class':s,'name':n,'status':'FAIL' if failed else 'PASS'} for s,n in expected]}}
        return not failed
    assert not check.run_release_qa_browser(suite,result,env,tmp_path,'node','cli','frontend')
    assert calls==list(cases_by_step)
    assert result['suites']['release-en-group-a-remaining']['status']=='NOT_RUN'
    assert result['group_gates']=={'group-a':'FAIL_OR_NOT_RUN','group-b':'PASS'}


def test_release_final_scope_is_exactly_the_ten_unclosed_routes():
    expected = {
        ('en', 'training-evaluate.spec.ts', 'PRODUCT-02 performs real neuro-fuzzy training, validation evaluation and reopen'),
        ('en', 'synthetic-practice-route.spec.ts', 'a first-time user can persist synthetic evidence and apply a frozen final-test policy'),
        ('en', 'training-evaluate.spec.ts', 'Studio traces a categorical tree sample through frozen ordinal codes and reopens it'),
        ('en', 'product-evidence-capture.spec.ts', 'PRODUCT-EVIDENCE captures the frozen V1 Studio route from persisted objects'),
        ('en', 'visual-foundation.spec.ts', 'P0 visual foundation \u203a light shell, minimum viewport, collapsed panels and keyboard focus'),
        ('en', 'visual-foundation.spec.ts', 'P0 visual foundation \u203a dark shell and controlled offline error'),
        ('en', 'studio-compact-shell.spec.ts', 'compact Studio keeps every workbench and optional panel reachable'),
        ('ru', 'practice-project-full-route.spec.ts', 'practice template persists data and reaches model, explanation and explicit final test'),
        ('ru', 'release-russian-stability.spec.ts', 'Russian stability route freezes native evidence and reopens without duplicate writes'),
    }
    actual = [(lang,spec,name) for _,lang,cases in check.RELEASE_FINAL_GROUPS for spec,name in cases]
    assert len(actual)==len(set(actual))==9 and set(actual)==expected
    assert all(len(cases)==1 for _,_,cases in check.RELEASE_FINAL_GROUPS)
    assert check.RELEASE_NATIVE_CASE==('pr01-close.spec.ts','CLOSE reopen: saved positive Research')
    prior={(lang,spec,name) for _,lang,cases in check.RELEASE_QA_GROUPS for spec,name in cases}
    assert set(actual)<=prior


def test_release_final_runs_all_independent_routes_after_failure(tmp_path):
    groups=check.RELEASE_FINAL_GROUPS
    result={'suites':{}};env={};calls=[]
    def suite(name,description,command,cwd,xml):
        group,lang,cases=groups[len(calls)]
        assert env['VITE_RUFLEX_UI_LANG']==lang
        assert '--retries=0' in command and '--update-snapshots=none' in command
        assert name==f'release-{lang}-{group}-pilot'
        calls.append(name)
        failed=len(calls)==1
        result['suites'][name]={'counts':{'failed':int(failed),'skipped':0,'total':1,'passed':int(not failed),'cases':[{'class':s,'name':n,'status':'FAIL' if failed else 'PASS'} for s,n in cases]}}
        return not failed
    assert not check.run_release_qa_browser(suite,result,env,tmp_path,'node','cli','frontend',groups)
    assert len(calls)==9
    assert list(result['group_gates'].values())==['FAIL_OR_NOT_RUN']+['PASS']*8


def test_release_last_three_exact_scope_and_independent_failure(tmp_path):
    expected = {
        ('en', 'product-evidence-capture.spec.ts', 'PRODUCT-EVIDENCE captures the frozen V1 Studio route from persisted objects'),
        ('en', 'studio-compact-shell.spec.ts', 'compact Studio keeps every workbench and optional panel reachable'),
        ('en', 'visual-foundation.spec.ts', 'P0 visual foundation \u203a dark shell and controlled offline error'),
    }
    groups=check.RELEASE_LAST_GROUPS
    actual=[(lang,spec,name) for _,lang,cases in groups for spec,name in cases]
    assert len(actual)==len(set(actual))==3 and set(actual)==expected
    assert all(len(cases)==1 for _,_,cases in groups)
    result={'suites':{}};env={};calls=[]
    def suite(name,description,command,cwd,xml):
        group,lang,cases=groups[len(calls)]
        assert env['VITE_RUFLEX_UI_LANG']==lang=='en'
        assert '--retries=0' in command and '--update-snapshots=none' in command
        assert name==f'release-en-{group}-pilot'
        assert command[3]==f'e2e/{cases[0][0]}'
        assert xml.name==name+'.xml'
        calls.append(name)
        failed=len(calls)==1
        result['suites'][name]={'counts':{'failed':int(failed),'skipped':0,'total':1,'passed':int(not failed),'cases':[{'class':s,'name':n,'status':'FAIL' if failed else 'PASS'} for s,n in cases]}}
        return not failed
    assert not check.run_release_qa_browser(suite,result,env,tmp_path,'node','cli','frontend',groups)
    assert len(calls)==3
    assert list(result['group_gates'].values())==['FAIL_OR_NOT_RUN','PASS','PASS']


def test_mint_gallery_receipt_checks_exact_names_and_dimensions(tmp_path):
    import struct
    # Minimal header fixture for the receipt's structural PNG check, not a
    # product screenshot or browser result.
    def fake_header(size):
        return b'\x89PNG\r\n\x1a\n' + struct.pack('>I',13) + b'IHDR' + struct.pack('>II', *size) + b'\x00' * 1100
    assert check.mint_screenshot_receipt(tmp_path)['captured']==0
    for name in check.MINT_SCREENSHOT_NAMES:
        size=(640,720) if name.startswith(('13_','14_')) else (1440,900)
        (tmp_path/name).write_bytes(fake_header(size))
    report=check.mint_screenshot_receipt(tmp_path)
    assert report['status']=='CAPTURED_PENDING_OWNER_REVIEW' and report['captured']==20
    assert len(report['files'])==20
    (tmp_path/check.MINT_SCREENSHOT_NAMES[0]).write_bytes(fake_header((640,720)))
    (tmp_path/check.MINT_SCREENSHOT_NAMES[1]).unlink()
    (tmp_path/'unexpected.png').write_bytes(b'bad')
    report=check.mint_screenshot_receipt(tmp_path)
    assert report['status']=='INCOMPLETE' and report['captured']==18
    assert report['invalid']==[check.MINT_SCREENSHOT_NAMES[0]]
    assert report['missing']==[check.MINT_SCREENSHOT_NAMES[1]]
    assert report['unexpected']==['unexpected.png']


def _polish_locks():
    import json, copy
    old=json.loads((Path(__file__).resolve().parents[1]/'frontend/package-lock.json').read_text(encoding='utf-8'))
    new=copy.deepcopy(old)
    for name, version in check.POLISH_MIN.items():
        new['packages']['node_modules/'+name]['version']='.'.join(map(str,version))
    return old,new


def test_polish_lock_accepts_only_compatible_dev_remediation():
    old,new=_polish_locks()
    diff=check.validate_polish_lock(old,new)
    assert {x['path'] for x in diff}=={'node_modules/glob','node_modules/minimatch','node_modules/ws'}
    # This fixture tests policy only, not the availability or integrity of npm releases.
    assert all(x['old']['dev'] and x['new']['dev'] for x in diff)


@pytest.mark.parametrize('kind',['unpatched','major','production','direct','unrelated','missing','declaration'])
def test_polish_lock_rejects_unsafe_or_incomplete_resolution(kind):
    old,new=_polish_locks(); pkgs=new['packages']
    if kind=='unpatched': pkgs['node_modules/ws']['version']='8.22.2'
    elif kind=='major': pkgs['node_modules/glob']['version']='15.0.0'
    elif kind=='production': pkgs['node_modules/react']['version']='19.9.9'
    elif kind=='direct': pkgs['node_modules/storybook']['version']='10.99.0'
    elif kind=='unrelated': pkgs['node_modules/unrelated-dev']={'version':'1.0.0','dev':True}
    elif kind=='missing': del pkgs['node_modules/ws']
    elif kind=='declaration': pkgs['']['dependencies']['react']='*'
    with pytest.raises(ValueError): check.validate_polish_lock(old,new)


def test_polish_requires_every_exact_browser_case_without_skip():
    for lang,total in [('en',7),('ru',5)]:
        cases=[{'class':f,'name':n,'status':'PASS','reason':None} for f,n in check.POLISH_CASES[lang]]
        counts={'total':total,'passed':total,'failed':0,'skipped':0,'cases':cases}
        assert check.polish_case_gate(counts,lang)
        assert not check.polish_case_gate({**counts,'cases':cases[:-1]},lang)
        assert not check.polish_case_gate({**counts,'skipped':1},lang)
        assert not check.polish_case_gate({**counts,'failed':1},lang)
        assert not check.polish_case_gate({**counts,'cases':[{**c,'name':'wrong'} for c in cases]},lang)


@pytest.mark.parametrize('failure',[None,'extra-file','lock-identity','archive-hash','inner-meta'])
def test_polish_uses_fixed_candidate_without_resolution_or_staging(tmp_path,failure):
    import json
    root=tmp_path/'original'; front=root/'frontend'; front.mkdir(parents=True)
    _,new=_polish_locks()
    lock=front/'package-lock.json';lock.write_text(json.dumps(new),encoding='utf-8')
    (front/'package.json').write_text('{}',encoding='utf-8')
    meta={'source_sha':'a'*40,'resolved_lock_sha256':check.sha(lock)}
    (root/'SOURCE_REVISION.json').write_text(json.dumps({**meta,'resolved_lock_sha256':'bad' if failure=='inner-meta' else meta['resolved_lock_sha256']}),encoding='utf-8')
    (root/'protected.py').write_text('do not change',encoding='utf-8')
    files=sorted(p for p in root.rglob('*') if p.is_file())
    (root/'MANIFEST.sha256').write_text(''.join(f'{check.sha(p)}  {p.relative_to(root).as_posix()}\n' for p in files),encoding='utf-8')
    original=check.verify(root);logs=tmp_path/'logs';logs.mkdir()
    archive=tmp_path/'candidate.zip'
    with zipfile.ZipFile(archive,'w') as z:
        for p in root.rglob('*'):
            if p.is_file():z.write(p,'RuFLEX_FINAL/'+p.relative_to(root).as_posix())
    meta['runtime']={'path':archive.name,'sha256':check.sha(archive)}
    if failure=='extra-file':
        (root/'scripts/__pycache__').mkdir(parents=True)
        (root/'scripts/__pycache__/installer.pyc').write_bytes(b'cache')
    elif failure=='lock-identity':meta['resolved_lock_sha256']='bad'
    elif failure=='archive-hash':meta['runtime']['sha256']='bad'
    if failure:
        with pytest.raises(ValueError):check.prepare_polish_runtime(root,original,tmp_path,logs,meta)
        assert not list(logs.glob('*.zip'))
        return
    descriptor=check.prepare_polish_runtime(root,original,tmp_path,logs,meta)
    assert check.verify(root)==original
    assert original['frontend/package-lock.json']==descriptor['resolved_lock_sha256']
    assert descriptor['build_id']=='aaaaaaa-'+descriptor['resolved_lock_sha256'][:12]
    assert (logs/descriptor['path']).read_bytes()==archive.read_bytes()
    assert (logs/'package-lock.checked.json').read_bytes()==lock.read_bytes()
    assert not (tmp_path/'security-stage').exists()
