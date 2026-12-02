"""Read-only original blob recovery; separate from the runtime and tests.
No upstream code is executed. No remote changes. Never overwrite candidate files.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, subprocess, tempfile, zipfile
from pathlib import Path, PurePosixPath

URL = 'https://github.com/fims9000/RuFLEX.git'
REFS = ('2333ca7b9961efccd8ca4db87db9ffa553a4285a', 'e40333e4919142a3c6306cde744d045979d3a9e7')
SCIENCE = ('research/', 'experiments/', 'docs/article/', 'docs/research/')


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args])


def blob_hash(data):
    return hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()


def safe_name(name):
    p = PurePosixPath(name)
    if not p.parts or p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name:
        raise ValueError(f'Unsafe archive path: {name}')
    return name


def read_tree(root, ref):
    result = {}
    folded = set()
    for line in git(root, 'ls-tree', '-r', '-z', '--full-tree', ref).split(b'\0'):
        if not line:
            continue
        meta, name = line.split(b'\t', 1)
        mode, kind, oid = meta.decode('ascii').split()
        name = safe_name(name.decode('utf-8'))
        if name.casefold() in folded or kind != 'blob' or mode not in ('100644', '100755'):
            raise ValueError(f'Unsupported tree member: {mode} {kind} {name}')
        result[name] = (oid, mode)
        folded.add(name.casefold())
    return result


def recover_snapshot(root, ref, dest, merge=None, existing=None, rows=None):
    tree = read_tree(root, ref)
    if merge is not None:
        collisions = {n.casefold(): n for n in existing}
    with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED, compresslevel=5) as out, subprocess.Popen(
        ['git', '-C', str(root), 'cat-file', '--batch'], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as proc:
        for name, (oid, mode) in sorted(tree.items()):
            proc.stdin.write((oid+'\n').encode()); proc.stdin.flush()
            hdr = proc.stdout.readline().decode('ascii').split()
            if len(hdr) != 3 or hdr[:2] != [oid, 'blob']:
                raise ValueError(f'Unexpected blob header: {hdr}')
            data = proc.stdout.read(int(hdr[2]))
            if proc.stdout.read(1) != b'\n' or blob_hash(data) != oid:
                raise ValueError(f'Blob verification failed: {name}')
            info = zipfile.ZipInfo(name); info.external_attr = int(mode, 8) << 16; info.compress_type = zipfile.ZIP_DEFLATED
            out.writestr(info, data)
            if merge is not None:
                current = existing.get(name)
                status = 'IDENTICAL' if current == oid else 'CANDIDATE_CHANGED' if current else 'ORIGINAL_ONLY'
                if current is None and name.casefold() in collisions:
                    raise ValueError(f'Case-fold collision: {name}')
                # All missing original files are preserved in the development archive.
                # Never replace a modified candidate file. Original snapshot retains both versions.
                if current is None:
                    merge.writestr('RuFLEX_FINAL/'+name, data)
                    status = 'RESTORED_ORIGINAL_BYTES'
                rows.append((name, oid, current or '', status, str(len(data))))
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError('git cat-file failed')
    with zipfile.ZipFile(dest) as z:
        if z.testzip() is not None or set(z.namelist()) != set(tree):
            raise ValueError('Original snapshot verification failed')
        for name, (oid, _) in tree.items():
            if blob_hash(z.read(name)) != oid:
                raise ValueError(f'Archived original blob differs: {name}')
    return tree


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--delivery', type=Path, default=Path(__file__).resolve().parent); args=ap.parse_args()
    delivery=args.delivery.resolve(); meta=json.loads((delivery/'SOURCE_REVISION.json').read_text(encoding='utf-8')); desc=meta['source_snapshot']; source=delivery/desc['path']
    if hashlib.sha256(source.read_bytes()).hexdigest()!=desc['sha256']:
        raise ValueError('Candidate source archive hash mismatch')
    output=Path(tempfile.mkdtemp(prefix='ORIGINAL_RECOVERY_', dir=delivery)); print('Recovery output:',output,flush=True)
    rows=[]; receipt={'source_sha':meta['source_sha'],'original_refs':REFS,'status':'FAIL','scientific_experiments_executed':False}
    try:
        with tempfile.TemporaryDirectory(prefix='rf_original_git_') as temp:
            root=Path(temp); subprocess.run(['git','-C',str(root),'init','--bare'],check=True)
            for ref in REFS:
                print('Fetching immutable revision:',ref,flush=True)
                subprocess.run(['git','-C',str(root),'fetch','--depth=1','--no-tags',URL,ref],check=True)
                if git(root,'rev-parse','FETCH_HEAD').decode().strip()!=ref:
                    raise ValueError('Unexpected original revision')
            full=output/'RuFLEX_DEVELOPMENT_WITH_ORIGINALS.zip'
            with zipfile.ZipFile(source) as candidate, zipfile.ZipFile(full,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as merged:
                existing={}
                for name in candidate.namelist():
                    if name.endswith('/'):continue
                    if not name.startswith('RuFLEX_FINAL/'):raise ValueError('Candidate prefix mismatch')
                    p=safe_name(name.removeprefix('RuFLEX_FINAL/')); b=candidate.read(name)
                    if p in existing:raise ValueError('Duplicate candidate path')
                    existing[p]=blob_hash(b); merged.writestr(name,b)
                tree=recover_snapshot(root,REFS[0],output/'ORIGINAL_2333ca7.zip',merged,existing,rows)
            legacy=recover_snapshot(root,REFS[1],output/'ORIGINAL_e40333e.zip')
            with zipfile.ZipFile(full) as z:
                if z.testzip() is not None:raise ValueError('Development ZIP CRC failed')
                for name, (oid,_) in tree.items():
                    if name not in existing and blob_hash(z.read('RuFLEX_FINAL/'+name))!=oid:raise ValueError(name)
                for name,oid in existing.items():
                    if blob_hash(z.read('RuFLEX_FINAL/'+name))!=oid:raise ValueError(name)
            with (output/'comparison.tsv').open('w',encoding='utf-8',newline='') as f:
                w=csv.writer(f,delimiter='\t');w.writerow(('path','original_git_blob','candidate_git_blob','status','original_bytes'));w.writerows(rows)
            science=[r for r in rows if r[0].startswith(SCIENCE)]
            receipt.update(status='RECOVERY_VERIFIED_REVIEW_REQUIRED',original_counts=[len(tree),len(legacy)],candidate_count=len(existing),restored=sum(r[3]=='RESTORED_ORIGINAL_BYTES' for r in rows),science_count=len(science),science_conflicts=[r[0] for r in science if r[3]=='CANDIDATE_CHANGED'])
            if receipt['science_conflicts']:receipt['status']='SCIENCE_CONFLICT_REVIEW_REQUIRED'
    except Exception as exc:
        receipt['error']=repr(exc); print('RECOVERY FAILED:',exc,flush=True)
    finally:
        (output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(receipt,indent=2),flush=True)
    return 0 if receipt['status']=='RECOVERY_VERIFIED_REVIEW_REQUIRED' else 1

if __name__=='__main__':raise SystemExit(main())
