"""Seed a new Colab session with byte-identical completed outer jobs."""
import argparse
import shutil
from pathlib import Path

import spec
from merge_checkpoints import same_experiment


def seed(output, checkpoints):
    manifest = spec.read(output/'manifest.json')
    jobs = {}
    candidates = {}
    for checkpoint in checkpoints:
        previous = spec.read(checkpoint/'manifest.json')
        if not same_experiment(previous,manifest):
            raise ValueError('Checkpoint differs in code, splits, parameters or installed packages')
        receipt = spec.read(checkpoint/'checkpoint.json')
        if spec.digest(checkpoint/'manifest.json')!=receipt['files']['manifest.json']:
            raise ValueError(f'Checkpoint manifest receipt mismatch: {checkpoint}')
        # same_experiment above already checked the frozen worker/splits and the two approved scheduler revisions.
        if {k:v for k,v in manifest.items() if k!='files'} == {k:v for k,v in previous.items() if k!='files'}:
            for name,digest in receipt['files'].items():
                if not name.startswith('pending_candidates/'):
                    continue
                candidate = (checkpoint/name).resolve()
                if not candidate.is_relative_to(checkpoint.resolve()) or spec.digest(candidate)!=digest:
                    raise ValueError(f'Pending candidate receipt mismatch: {name}')
                path = Path(name).relative_to('pending_candidates')
                if path in candidates and candidates[path][1]!=digest:
                    raise ValueError(f'Conflicting pending candidate: {path}')
                candidates[path] = (candidate,digest,receipt['archive_sha256'])
        for result in sorted(checkpoint.glob('*/*/*/fold_*/result.json')):
            job = result.parent
            path = job.relative_to(checkpoint)
            protocol,model,seed_text,fold_text = path.parts
            if (protocol not in spec.PROTOCOLS or model not in spec.MODELS
                    or seed_text not in {str(s) for s in spec.SEEDS}
                    or fold_text not in {f'fold_{n}' for n in range(5)}):
                raise ValueError(f'Unexpected job path: {path}')
            if spec.read(job/'resources.json')['exit_code']!=0:
                raise ValueError(f'Incomplete previous job: {path}')
            files = {item.relative_to(checkpoint).as_posix():spec.digest(item)
                     for item in sorted(job.iterdir()) if item.is_file()}
            expected = {name:digest for name,digest in receipt['files'].items()
                        if name.startswith(path.as_posix()+'/')}
            if files!=expected:
                raise ValueError(f'Checkpoint receipt mismatch: {path}')
            if path in jobs and jobs[path][1]!=files:
                raise ValueError(f'Conflicting duplicates: {path}')
            if (output/path).exists():
                raise FileExistsError(output/path)
            jobs[path] = (job,files,receipt['archive_sha256'])
    if not jobs:
        raise ValueError('No verified jobs available to seed')
    for path,(job,_,_) in jobs.items():
        shutil.copytree(job,output/path)
    carried = {}
    for path,(candidate,digest,archive_sha) in candidates.items():
        if path.parent in jobs:
            continue
        target = output/path
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as stream:
            stream.write(candidate.read_bytes())
        carried[path.as_posix()] = dict(archive_sha256=archive_sha,sha256=digest)
    if carried:
        spec.save(output/'seeded_candidates.json',carried)
    spec.save(output/'seeded_jobs.json',{p.as_posix(): digest for p,(_,_,digest) in jobs.items()})
    print(f'Seeded {len(jobs)} completed jobs. Export subsequent checkpoints with --after.',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('checkpoints',nargs='+',type=Path)
    args = parser.parse_args()
    seed(args.output,args.checkpoints)
