"""Build and verify credential-free archives for issue #10."""
import argparse
import hashlib
import json
import re
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

TASK = Path(__file__).resolve().parents[1]
ROOT = TASK.parents[1]
GAP = TASK.relative_to(ROOT).as_posix()
PROJECT = ROOT / 'final_project'
AUDIT = {'splits.json', 'split_audit.csv', 'prior_fold_overlap.csv', 'data_audit.json',
         'oof_errors.csv', 'oof_fold_summary.csv', 'near_zero_cases.csv'}
FINAL = AUDIT | {'magpie/preparation.json', 'magpie/features.npz'}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def source_names():
    fixed = [
        'downloads/matbench/matbench_expt_gap.json.gz',
        'downloads/matbench/matbench_expt_is_metal.json.gz',
        'matbench/matbench_v0.1_validation.json',
        'final_project/audit_band_gaps.py',
        'final_project/prepare_features.py',
        'final_project/matbench_expt_is_metal/src/grouped_classifier/spec.py',
        'final_project/matbench_expt_is_metal/runs/paired_error_analysis/v1-20261202/join_audit.json',
        'final_project/runs/screening-round2/oof.csv.gz',
        'final_project/runs/zhuo-round2/oof.csv.gz',
        'final_project/runs/zhuo-round2/summary.json',
    ]
    return sorted(fixed + [
        f'final_project/runs/official-v1/fold_{i}/{name}'
        for i in range(5) for name in ('predictions.csv', 'metrics.json')
    ] + [f'{GAP}/{name}' for name in (
        'pyproject.toml', 'uv.lock', 'src/prepare.py', 'src/transfer.py', 'src/run_colab.py',
        'src/verify.py', 'analyses/issue10_improvement_colab.ipynb'
    )])


def pack(path, files, metadata):
    hashes = {}
    with zipfile.ZipFile(path, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, source in sorted(files.items()):
            payload = source.read_bytes()
            archive.writestr(name, payload)
            hashes[name] = hashlib.sha256(payload).hexdigest()
        archive.writestr('inventory.json', json.dumps(dict(metadata, files=hashes), sort_keys=True))
    return sha(path)


def unpack(path, expected, out, kind):
    if not re.fullmatch(r'[0-9a-f]{64}', expected) or sha(path) != expected:
        raise ValueError('Archive SHA256 mismatch')
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as directory:
        staged = Path(directory) / 'verified'
        staged.mkdir()
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            if 'inventory.json' not in names or len(names) != len(set(names)) or archive.testzip():
                raise ValueError('Invalid archive inventory or CRC')
            meta = json.loads(archive.read('inventory.json'))
            records = meta['files']
            if meta['kind'] != kind or set(names) != set(records) | {'inventory.json'}:
                raise ValueError('Archive type or inventory mismatch')
            if kind == 'source' and set(records) != set(source_names()):
                raise ValueError('Unexpected source inventory')
            allowed = {'source.zip', 'execution.log', 'run_state.json', 'result/checkpoint.json'}
            if kind == 'snapshot' and (
                not {'source.zip', 'execution.log', 'run_state.json'} <= set(records)
                or set(records) - (allowed | {f'result/{name}' for name in FINAL})
            ):
                raise ValueError('Unexpected snapshot inventory')
            for name, checksum in records.items():
                member = PurePosixPath(name)
                target = staged / name
                if (member.is_absolute() or '..' in member.parts or '\\' in name or ':' in name
                        or not target.resolve().is_relative_to(staged.resolve())):
                    raise ValueError(f'Unsafe ZIP path: {name}')
                content = archive.read(name)
                if hashlib.sha256(content).hexdigest() != checksum:
                    raise ValueError(f'File SHA256 mismatch: {name}')
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
        (staged / 'inventory.json').write_text(json.dumps(meta, sort_keys=True) + '\n', encoding='utf-8')
        staged.rename(out)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    source = sub.add_parser('source')
    source.add_argument('archive', type=Path)
    restore = sub.add_parser('unpack-source')
    restore.add_argument('archive', type=Path)
    restore.add_argument('sha256')
    restore.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.command == 'source':
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        print(pack(args.archive, {name: ROOT / name for name in source_names()}, {'kind': 'source'}))
    else:
        unpack(args.archive, args.sha256, args.output, 'source')
        print(f'Source verified: {args.sha256}')


if __name__ == '__main__':
    main()

