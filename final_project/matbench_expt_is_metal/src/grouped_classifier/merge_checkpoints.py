"""Combine validated model/protocol shards while retaining each session's provenance."""
import argparse
import shutil
import tempfile
from pathlib import Path

import spec
import verify

IDENTITY = ('split_sha256','search','seeds','files','versions')
LEGACY_TRAIN_SHA = '8c23ccd655d2f6cd74a61a19c50f47c10aa6208a77c766fb18422bad497a5ae6'
CPU_TRAIN_SHA = '02f1128a457402e9d86de838f956bcb8933453ac5731631826fc0a8bb610879d'
SHARD_TRAIN_SHA = 'ea81a52f0e5339a95aba9537413b0f2f39804ae7287a1d62c8321bc3232f592b'


def same_experiment(left, right):
    if all(left[key]==right[key] for key in IDENTITY):
        return True
    if any(left[key]!=right[key] for key in IDENTITY if key!='files'):
        return False
    a, b = dict(left['files']),dict(right['files'])
    training = {a.pop('train.py'),b.pop('train.py')}
    # Approved revisions change only scheduling and hardware discovery, never worker logic.
    return a==b and training<={LEGACY_TRAIN_SHA,CPU_TRAIN_SHA,SHARD_TRAIN_SHA}


def merge(sources, output):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory)/'verified'
        staged.mkdir()
        manifests, jobs, carried = {}, {}, {}
        for source in sources:
            receipt = spec.read(source/'checkpoint.json')
            for name, expected in receipt['files'].items():
                path = (source/name).resolve()
                if not path.is_relative_to(source.resolve()) or spec.digest(path)!=expected:
                    raise ValueError(f'Checkpoint artifact changed: {name}')
            digest = receipt['archive_sha256']
            manifest = spec.read(source/'manifest.json')
            if manifests:
                first = next(iter(manifests.values()))
                if not same_experiment(manifest,first):
                    raise ValueError('Cannot merge different experiment code, inputs or packages')
            manifests[digest] = manifest
            if 'seeded_candidates.json' in receipt['files']:
                carried[digest] = spec.read(source/'seeded_candidates.json')
            for result in sorted(source.glob('*/*/*/fold_*/result.json')):
                relative = result.parent.relative_to(source)
                key = relative.as_posix()
                files = {p.relative_to(result.parent).as_posix():spec.digest(p)
                         for p in result.parent.rglob('*') if p.is_file()}
                if any(receipt['files'].get(f'{key}/{n}')!=h for n,h in files.items()):
                    raise ValueError(f'Unverified source evidence: {key}')
                if key in jobs:
                    if jobs[key]['files']!=files:
                        raise ValueError(f'Conflicting duplicate outer job: {key}')
                    continue
                shutil.copytree(result.parent,staged/relative)
                jobs[key] = dict(archive_sha256=digest, files=files)
        spec.save(staged/'manifest.json',next(iter(manifests.values())))
        spec.save(staged/'session_provenance.json',dict(manifests=manifests,jobs=jobs,seeded_candidates=carried))
        verify.verify(staged,partial=True)
        staged.rename(output)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('sources',nargs='+',type=Path)
    args=parser.parse_args()
    merge(args.sources,args.output)
