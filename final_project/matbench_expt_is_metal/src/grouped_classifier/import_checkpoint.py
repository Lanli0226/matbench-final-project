"""Recover completed jobs from a dedicated Colab session without modifying that run."""
import argparse
import math
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

import spec
import verify


def recover(archive_path, output, previous=()):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        temp = Path(directory)
        staged = temp/'verified'
        staged.mkdir()
        with zipfile.ZipFile(archive_path) as archive:
            entries = archive.namelist()
            if len(set(entries)) != len(entries) or archive.testzip() is not None:
                raise ValueError('Invalid ZIP inventory or CRC')
            for name in entries:
                path = PurePosixPath(name)
                if (path.is_absolute() or '..' in path.parts or '\\' in name
                        or not (temp/name).resolve().is_relative_to(temp.resolve())):
                    raise ValueError(f'Unsafe ZIP member: {name}')
            archive.extractall(temp/'raw')
        raw = temp/'raw'
        source = raw if (raw/'manifest.json').exists() else raw/'issue3-run'
        shutil.copy2(source/'manifest.json', staged/'manifest.json')
        prior_files = {}
        for checkpoint in previous:
            receipt = spec.read(checkpoint/'checkpoint.json')
            for name, digest in receipt['files'].items():
                if name.split('/')[0] not in spec.PROTOCOLS:
                    continue
                path = (checkpoint/name).resolve()
                if not path.is_relative_to(checkpoint.resolve()) or spec.digest(path)!=digest:
                    raise ValueError(f'Previous checkpoint artifact changed: {name}')
                if name in prior_files and prior_files[name]!=digest:
                    raise ValueError(f'Conflicting previous checkpoints: {name}')
                prior_files[name] = digest
        seeded_jobs = source/'seeded_jobs.json'
        if seeded_jobs.is_file():
            missing = [job for job in spec.read(seeded_jobs)
                       if f'{job}/result.json' not in prior_files]
            if missing:
                raise ValueError(f'Pass --after for checkpoints with seeded jobs: {missing[:3]}')
        if (source/'seeded_candidates.json').is_file():
            shutil.copy2(source/'seeded_candidates.json',staged/'seeded_candidates.json')
        pending_count = 0
        for protocol in spec.PROTOCOLS:
            for model in spec.MODELS:
                for seed in spec.SEEDS:
                    for fold in range(5):
                        path = Path(protocol)/model/str(seed)/f'fold_{fold}'
                        job = source/path
                        result, resources = job/'result.json', job/'resources.json'
                        if result.is_file() and resources.is_file() and spec.read(resources)['exit_code']==0:
                            if (path/'result.json').as_posix() in prior_files:
                                for item in job.iterdir():
                                    if item.is_file() and prior_files.get((path/item.name).as_posix())!=spec.digest(item):
                                        raise ValueError(f'Prior job differs in new archive: {path}')
                                expected = {n for n in prior_files if n.startswith(path.as_posix()+'/')}
                                if expected != {(path/p.name).as_posix() for p in job.iterdir() if p.is_file()}:
                                    raise ValueError(f'Prior job inventory differs: {path}')
                                continue
                            shutil.copytree(job,staged/path)
                        elif model.endswith('_tuned'):
                            for i, config in enumerate(spec.SEARCH[model.removesuffix('_tuned')]):
                                name = f'candidate_{i:02d}.json'
                                candidate = job/name
                                if not candidate.is_file():
                                    continue
                                value = spec.read(candidate)
                                if (value['config']!=config or len(value['inner'])!=3
                                        or not all(0<=row[k]<=1 for row in value['inner'] for k in ('ba','auc'))
                                        or not all(math.isfinite(row[k]) and row[k]>=0
                                                   for row in value['inner'] for k in ('fit_seconds','predict_seconds'))):
                                    raise ValueError(f'Invalid pending candidate: {path/name}')
                                target = staged/'pending_candidates'/path/name
                                target.parent.mkdir(parents=True, exist_ok=True)
                                shutil.copy2(candidate,target)
                                pending_count += 1
        verify.verify(staged,partial=True)
        count = spec.read(staged/'verified_summary.json')['verified_outer']
        if count == 0 and pending_count==0:
            raise ValueError('Checkpoint contains no new folds or pending candidates')
        spec.save(staged/'checkpoint.json',dict(archive_sha256=spec.digest(archive_path),verified_outer=count,
                   pending_candidates=pending_count,
                   files={p.relative_to(staged).as_posix():spec.digest(p) for p in sorted(staged.rglob('*')) if p.is_file()}))
        staged.rename(output)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--after',type=Path,action='append',default=[])
    args=parser.parse_args()
    recover(args.archive,args.output,args.after)
