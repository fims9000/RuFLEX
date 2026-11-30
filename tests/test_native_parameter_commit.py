"""S02: real fitted models, exact byte identities and hostile/retried publication."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from threading import Event
from uuid import UUID, uuid4, uuid5
import zipfile

import pytest
import torch

from ruflex.application.artifacts import ArtifactStore
from ruflex.application.expert_package import verify_expert_package
from ruflex.application.expert_requests import _connect
from test_expert_root_continuation import original, checked, tune, fit_trace, CONFIG
from test_native_parameter_preview import spec, draft, tree


def request(client, url, parent=None, value='-0'):
    return {**draft(spec(client, url, parent), value=value), 'request_id': str(uuid4())}


def commit(client, url, req):
    return checked(client.post(url + '/native-parameters/commit', json=req))


def state(root, model):
    return torch.load(ArtifactStore(root)._blob(model), weights_only=True, map_location='cpu')['state_dict']


def bits(tensor):
    return tensor.contiguous().view(torch.uint8).numpy().tobytes()


@pytest.mark.parametrize('bounded', [False, True])
def test_child_identity_all_consumers_exact_warm_start(original, bounded, monkeypatch):
    client, root, session, run, url = original
    bounds = checked(client.post(url, json={'parent_revision_id': None, 'rules': [
        {'feature':'x','operator':'>','threshold':.7,'bound':'lower','value':9}]})) if bounded else None
    parent = bounds['revision_id'] if bounds else None
    req = request(client, url, parent)
    old = state(root, req['binding']['parent_model_sha256'])
    calls = fit_trace(monkeypatch)
    rng = torch.random.get_rng_state().clone()
    child = commit(client, url, req)
    rid = child['revision_id']
    assert not calls and torch.equal(rng, torch.random.get_rng_state())
    assert rid == str(uuid5(UUID(req['request_id']), 'native_parameter_edit'))
    assert child['kind'] == 'native_parameter_edit' and child['schema_version'] == 3
    assert child['parent_revision_id'] == parent and child['rules'] == (bounds['rules'] if bounded else [])
    assert child['audit']['binding'] == req['binding'] and child['audit']['request_id'] == req['request_id']
    edit = child['audit']['edits'][0]
    assert edit['expected_before'] == req['edits'][0]['expected_before'] and edit['after_bits'] == '80000000'
    assert edit['raw_after'] == '-0' and child['fine_tuning_epochs'] is None
    assert child['model_sha256'] != run['model_artifact_sha256']
    current = state(root, child['model_sha256'])
    expected = {k:v.clone() for k,v in old.items()}
    expected['decision_layer.rule_bias'][0,0] = -0.
    assert current.keys() == expected.keys()
    for k, t in expected.items():
        assert (t.dtype, t.shape, bits(t)) == (current[k].dtype, current[k].shape, bits(current[k]))
        assert bits(old[k]) == bits(state(root, run['model_artifact_sha256'])[k])
    assert commit(client,url,req) == child
    assert client.post(url+'/native-parameters/commit',json={**req,'edits':[{**req['edits'][0],'value':'0.25'}]}).status_code == 409
    assert spec(client, url, rid)['binding']['parent_model_sha256'] == child['model_sha256']
    pred = checked(client.post(url+'/predict',json={'inputs':{'x':.9,'z':1},'revision_id':rid}))
    assert pred['model_sha256'] == child['model_sha256']
    assert pred['final_prediction'] == (max(9,pred['base_prediction']) if bounded else pred['base_prediction'])
    for route, extra in [('/batches',{'csv_text':'x,z\n0.9,1\n'}),('/validation',{})]:
        batch = checked(client.post(url+route,json={'revision_id':rid,**extra}))
        assert batch['model_sha256'] == child['model_sha256']
        assert next(b for b in checked(client.get(url+'/batches'),200) if b['batch_id']==batch['batch_id']) == batch
    grand = tune(client, url, rid, config=CONFIG)
    assert len(calls)==1 and grand['parent_revision_id']==rid and grand['rules']==child['rules']
    assert all(bits(t)==bits(calls[0][1][k]) for k,t in expected.items())
    assert grand['split_identity']==child['split_identity']==run['split']['split_identity']
    assert grand['preprocessing_sha256']==run['preprocessing_artifact_sha256']
    start_rng = torch.random.get_rng_state().clone()
    assert checked(client.get(url+'/native-rules',params={'revision_id':rid}),200)['model_sha256']==child['model_sha256']
    diff = checked(client.get(url+'/compare',params={'baseline_id':rid,'candidate_id':grand['revision_id']}),200)
    assert diff['native_changes'] and torch.equal(start_rng,torch.random.get_rng_state())
    package = client.get(url+'/packages/'+grand['revision_id'])
    assert package.status_code==200 and verify_expert_package(package.content)['valid']
    nodes=checked(client.get(f'/api/projects/{session}/lineage'),200)['nodes']
    assert any(n['bindings'].get('revision_id')==rid and n['kind']=='expert_revision' and 'параметр' in n['label'].lower() for n in nodes)
    assert checked(client.get(f'/api/projects/{session}/integrity'),200)['status']=='PASS'
    assert client.post('/api/projects/close',json={'session_id':session}).status_code==204
    reopen = checked(client.post('/api/projects/open',json={'path':str(root),'read_only':True}),200)
    readonly=url.replace(session,reopen['session_id'])
    before=tree(root)
    assert client.post(readonly+'/native-parameters/commit',json=req).status_code==403
    assert child in checked(client.get(readonly),200)['revisions'] and tree(root)==before


def test_inspector_and_compare_leave_global_rng_unchanged(original):
    client, _, _, _, url = original
    a=tune(client,url)
    b=tune(client,url,a['revision_id'])
    start=torch.random.get_rng_state().clone()
    for path,params in [('/native-rules',{}),('/native-rules',{'revision_id':b['revision_id']}),
                        ('/compare',{'baseline_id':a['revision_id'],'candidate_id':b['revision_id']})]:
        checked(client.get(url+path,params=params),200)
        assert torch.equal(start,torch.random.get_rng_state()), path


def test_invalid_noop_and_stale_create_no_child_or_artifact(original):
    client,root,_,_,url=original
    catalog=spec(client,url,None)
    req=request(client,url)
    raw=next(t for t in catalog['tensors'] if t['key']=='decision_layer.rule_bias')['values'][0]['raw']['decimal']
    before=set(ArtifactStore(root).blob_root.rglob('*'))
    for patch in [{'value':raw},{'value':'0.1'},{'expected_before':'ffffffff'},{'tensor_key':'input_indices'}]:
        bad={**req,'request_id':str(uuid4()),'edits':[{**req['edits'][0],**patch}]}
        assert client.post(url+'/native-parameters/commit',json=bad).status_code in (409,422)
    assert not checked(client.get(url),200)['revisions']
    assert set(ArtifactStore(root).blob_root.rglob('*'))==before


@pytest.mark.parametrize('after_revision',[False,True])
def test_exact_recovery_after_publication_interruption(original,monkeypatch,after_revision):
    from ruflex.application import native_parameter_commit as service
    client,root,session,_,url=original
    req=request(client,url)
    real=service._save_revision
    def fail(root, revision):
        if after_revision: real(root,revision)
        raise OSError('injected disk interruption')
    monkeypatch.setattr(service,'_save_revision',fail)
    assert client.post(url+'/native-parameters/commit',json=req).status_code==503
    assert len(checked(client.get(url),200)['revisions']) == int(after_revision)
    blobs=tree(ArtifactStore(root).blob_root)
    monkeypatch.setattr(service,'_save_revision',real)
    assert client.post('/api/projects/close', json={'session_id':session}).status_code == 204
    reopened = checked(client.post('/api/projects/open', json={'path':str(root)}), 200)
    url = url.replace(session, reopened['session_id'])
    recovered=commit(client,url,req)
    assert tree(ArtifactStore(root).blob_root)==blobs and checked(client.get(url),200)['revisions']==[recovered]
    with _connect(root) as db:
        result=db.execute('select result_json from requests where request_id=?',(req['request_id'],)).fetchone()
        assert json.loads(result[0])==recovered


def test_double_submit_and_reader_during_publish(original,monkeypatch):
    from ruflex.application import native_parameter_commit as service
    client,_,_,_,url=original
    req=request(client,url)
    entered,release=Event(),Event()
    real=service._save_revision
    def hold(root,rev):
        entered.set()
        assert release.wait(5)
        return real(root,rev)
    monkeypatch.setattr(service,'_save_revision',hold)
    with ThreadPoolExecutor(max_workers=2) as pool:
        a=pool.submit(commit,client,url,req)
        assert entered.wait(5)
        b=pool.submit(commit,client,url,req)
        try: assert checked(client.get(url),200)['revisions']==[]
        finally: release.set()
        assert a.result()==b.result()
    assert len(checked(client.get(url),200)['revisions'])==1


def test_rehashed_undeclared_weight_fails_local_and_static_verifiers(original):
    client,root,session,run,url=original
    req=request(client,url)
    child=commit(client,url,req)
    rid=child['revision_id']
    pkg=client.get(url+'/packages/'+rid)
    assert pkg.status_code==200
    store=ArtifactStore(root)
    old_sha=child['model_sha256']
    old_bytes=store._blob(old_sha).read_bytes()
    old_state=state(root,old_sha)
    slot=list(old_state).index('decision_layer.rule_weights')
    out=BytesIO()
    with zipfile.ZipFile(BytesIO(old_bytes)) as original_zip, zipfile.ZipFile(out,'w') as altered:
        for info in original_zip.infolist():
            data=original_zip.read(info)
            if info.filename.endswith('/data/'+str(slot)):
                data=bytes([data[0] ^ 1])+data[1:]
            altered.writestr(info,data)
    wrong=out.getvalue()
    wrong_state=torch.load(BytesIO(wrong),weights_only=True)['state_dict']
    assert bits(wrong_state['decision_layer.rule_weights']) != bits(old_state['decision_layer.rule_weights'])
    assert bits(wrong_state['decision_layer.rule_bias']) == bits(old_state['decision_layer.rule_bias'])
    new_sha=sha256(wrong).hexdigest()
    from ruflex.application.artifacts import ArtifactMetadata
    meta=json.loads(store._record(old_sha).read_bytes())
    store.ingest_bytes(wrong,metadata=ArtifactMetadata.model_validate({k:meta[k] for k in ArtifactMetadata.model_fields}))
    child['model_sha256']=new_sha
    path=root/'analyses'/'strict-expert-rules'/run['run_id']/'revisions'/f'{rid}.json'
    path.write_text(json.dumps(child))
    assert client.get(url).status_code==422
    assert client.get(url+'/native-rules',params={'revision_id':rid}).status_code==422
    assert client.post(url+'/native-parameters/commit',json=req).status_code in (409,422)
    issues=checked(client.get(f'/api/projects/{session}/integrity'),200)['issues']
    assert any(i['code']=='STRICT_EXPERT_EVIDENCE_INVALID' for i in issues)
    with zipfile.ZipFile(BytesIO(pkg.content)) as z: entries={name:z.read(name) for name in z.namelist()}
    manifest=json.loads(entries.pop('manifest.json'))
    del entries['blobs/'+old_sha]
    entries['blobs/'+new_sha]=wrong
    entries[f'revisions/{rid}.json']=json.dumps(child).encode()
    manifest['entries']={k:{'size_bytes':len(v),'sha256':sha256(v).hexdigest()} for k,v in entries.items()}
    with BytesIO() as out:
        with zipfile.ZipFile(out,'w') as z:
            z.writestr('manifest.json',json.dumps(manifest))
            for k,v in entries.items():z.writestr(k,v)
        with pytest.raises(ValueError):verify_expert_package(out.getvalue())


@pytest.mark.parametrize('text,expected', [('0.1','3dcccccd'), ('1.000000059604644775390625','3f800000'),
    ('1.0000000596046447753906250000000000001','3f800001'), ('-1e-9999999','80000000')])
def test_rounding_offer_stays_a_rejected_exact_draft(original,text,expected):
    client,root,_,_,url=original
    req=draft(spec(client,url,None),value=text)
    before=tree(root)
    rejected=client.post(url+'/native-parameters/preview',json=req)
    assert rejected.status_code==422
    offer=rejected.json()['detail']['suggestion']
    assert offer['value']==text and offer['nearest']['bits']==expected
    assert offer['tensor_key']==req['edits'][0]['tensor_key'] and offer['index']==req['edits'][0]['index']
    req['edits'][0]['value']=offer['nearest']['decimal']
    assert checked(client.post(url+'/native-parameters/preview',json=req),200)['changes'][0]['raw_after']==offer['nearest']
    assert tree(root)==before


def test_static_transport_checks_native_edit_without_loading_model(original, monkeypatch):
    client, _, _, _, url = original
    child = commit(client, url, request(client, url))
    response = client.get(url+'/packages/'+child['revision_id'])
    assert response.status_code == 200

    def forbidden(*args, **kwargs):
        pytest.fail('Static transport verification decoded a model')

    monkeypatch.setattr(torch, 'load', forbidden)
    assert verify_expert_package(response.content)['valid']


@pytest.mark.parametrize('damage', ['producer', 'receipt', 'audit'])
def test_rejects_tampered_native_provenance(original, damage):
    client, root, _, run, url = original
    req = request(client, url)
    child = commit(client, url, req)
    rid = child['revision_id']
    if damage == 'producer':
        store = ArtifactStore(root)
        path = store._record(child['model_sha256'])
        record = json.loads(path.read_bytes())
        record['producer']['version'] = '2'
        path.write_text(json.dumps(record))
    elif damage == 'receipt':
        with _connect(root) as db:
            db.execute('update requests set payload_hash=? where request_id=?', ('0'*64, req['request_id']))
    else:
        path = root/'analyses'/'strict-expert-rules'/run['run_id']/'revisions'/f'{rid}.json'
        child['audit']['binding']['structure_sha256'] = '0'*64
        path.write_text(json.dumps(child))
    assert client.get(url).status_code == 422
    assert client.post(url+'/inference', json={'revision_id':rid,'inputs':{'x':1.,'z':2.}}).status_code == 422
    assert client.post(url+'/jobs', json={'revision_id':rid,'epochs':1}).status_code == 422
    assert client.get(url+'/packages/'+rid).status_code == 422
