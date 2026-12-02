"""Copies of the already accepted synthetic Research; no model fit or TEST evaluation."""
from pathlib import Path
from uuid import UUID
import json
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def prepare(work: Path):
    from ruflex.application import research as re, training as tr
    from ruflex.application.jobs import persist_job
    from ruflex.application.artifacts import ArtifactStore
    projects = work / 'projects'
    projects.mkdir(parents=True, exist_ok=True)
    positive = projects / 'research-positive'
    positive.mkdir()
    with zipfile.ZipFile(ROOT / 'examples/release_01/close-research-fixture.zip') as archive:
        assert archive.testzip() is None
        assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in archive.namelist())
        archive.extractall(positive)
    jobs = re.list_experiments(positive)
    assert len(jobs) == 1
    job = jobs[0]
    view = re.experiment_view(positive, job.job_id)
    assert len(view['cells']) == 4 and all(c['status'] == 'SUCCEEDED' and c['final_test_id'] is None for c in view['cells'])
    assert not tr._research_access_path(positive, job.request['dataset']['dataset_fingerprint']).exists()
    for suffix in ('swap', 'interrupted', 'partial', 'damaged'):
        target = projects / ('research-' + suffix)
        shutil.copytree(positive, target)
        j = re._load(target, job.job_id)
        if suffix == 'swap':
            for k in ('run','evaluation'):
                a,b = f'1:17:{k}', f'2:17:{k}'
                j.output[a],j.output[b] = j.output[b],j.output[a]
            persist_job(target,j)
        elif suffix == 'interrupted':
            tr.record_research_test_access(target, j.request['dataset']['dataset_fingerprint'], [c['evaluation_id'] for c in view['cells']], str(j.job_id))
            j.output['final_test_state'] = 'RUNNING'
            persist_job(target,j)
        elif suffix == 'partial':
            j.output.pop('comparison_id',None)
            j.output['comparison_error'] = 'Synthetic negative fixture: comparison not saved'
            persist_job(target,j)
        else:
            digest = view['cells'][0]['model_artifact_sha256']
            ArtifactStore(target)._blob(digest).unlink()
    (work / 'fixture.json').write_text(json.dumps({'job_id':str(job.job_id),'cells':view['cells'],'synthetic_marker_only':True},indent=2),encoding='utf-8')
    return job.job_id, view

if __name__ == '__main__':
    import sys
    prepare(Path(sys.argv[1]))
