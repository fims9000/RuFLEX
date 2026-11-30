from concurrent.futures import ThreadPoolExecutor

from ruflex.application.jobs import Job, load_job, persist_job, list_jobs


def test_concurrent_job_status_updates_and_polling_are_complete(tmp_path):
    job = Job(kind='concurrent_metadata_check')
    persist_job(tmp_path, job)
    def writer():
        for i in range(60):
            persist_job(tmp_path, job.model_copy(update={'message': str(i)}))
    def reader():
        for _ in range(100):
            saved = load_job(tmp_path, job.job_id)
            assert saved.job_id == job.job_id
            assert list_jobs(tmp_path)[0].job_id == job.job_id
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(writer), pool.submit(reader), pool.submit(reader)]
        for future in futures:
            future.result()
    assert load_job(tmp_path, job.job_id).message == '59'


def test_cancel_and_worker_claim_have_one_consistent_winner(tmp_path):
    from threading import Barrier
    from ruflex.application.jobs import claim_queued_job, cancel_queued_job, JobStatus, JobStateError
    for _ in range(20):
        job = persist_job(tmp_path, Job(kind='claim_cancel_race'))
        barrier = Barrier(2)
        def claim():
            barrier.wait()
            return claim_queued_job(tmp_path, job.job_id)
        def cancel():
            barrier.wait()
            try:
                return cancel_queued_job(tmp_path, job.job_id)
            except JobStateError:
                return None
        with ThreadPoolExecutor(max_workers=2) as pool:
            started, cancelled = pool.submit(claim), pool.submit(cancel)
            started, cancelled = started.result(), cancelled.result()
        saved = load_job(tmp_path, job.job_id)
        if started is None:
            assert cancelled is not None and saved.status == JobStatus.CANCELLED
        else:
            assert cancelled is None and saved.status == JobStatus.RUNNING
