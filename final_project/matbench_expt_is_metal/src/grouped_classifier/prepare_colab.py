"""Create the credential-free source archive for the private GitHub notebook."""
import argparse
import json
import zipfile
from pathlib import Path

import spec


def package(output, resume=False, shard=None):
    files = [*spec.INPUTS, spec.SPLITS, *spec.HERE.glob('*.py'),
             *(spec.HERE.parent/'classifier_comparison'/n for n in ('run.py','verify.py')),
             *(spec.TASK/'environments/classifier_comparison'/n for n in ('pyproject.toml','uv.lock')),
             *[p for p in spec.HISTORY.rglob('*') if p.is_file()],
             spec.TASK/'reports/grouped_classifier_protocol.md']
    if resume:
        for checkpoint in sorted(spec.RUN.glob('colab-checkpoint-*')):
            receipt = checkpoint/'checkpoint.json'
            for path,digest in spec.read(receipt)['files'].items():
                source = (checkpoint/path).resolve()
                if not source.is_relative_to(checkpoint.resolve()) or spec.digest(source)!=digest:
                    raise ValueError(f'Checkpoint artifact changed: {path}')
                if path.split('/')[0] in (*spec.PROTOCOLS,'pending_candidates') or path=='manifest.json':
                    files.append(source)
            files.append(receipt)
    records = {p.relative_to(spec.ROOT).as_posix():spec.digest(p) for p in sorted(files)}
    assignment = None
    if shard:
        if not resume:
            raise ValueError('Shard source requires verified checkpoints')
        jobs = {'A': [(5910,4), *((5911,i) for i in range(4))],
                'B': [(5911,4), *((5912,i) for i in range(5))]}
        assignment = json.dumps(dict(shard=shard,jobs=jobs[shard])).encode()
        import hashlib
        records['issue3-shard.json'] = hashlib.sha256(assignment).hexdigest()
    with zipfile.ZipFile(output,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for name in records:
            if name=='issue3-shard.json':
                z.writestr(name,assignment)
                continue
            z.write(spec.ROOT/name,name)
        z.writestr('.comparison_source.json',json.dumps(records,sort_keys=True))
    print(f'Packed {len(records)} files; SHA256 {spec.digest(output)}')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--shard',choices=('A','B'))
    args=parser.parse_args()
    package(args.output,args.resume,args.shard)
