"""Merge shard outputs from separate runtimes into one directory for verify.py.

Each source is a shard ZIP (or extracted directory) written by train.py. Manifests must match
except for the platform string; identical duplicate folds are kept once, differing ones are refused.
"""
import argparse
import hashlib
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

import spec

g = spec.grouped


def unpack(source, scratch):
    if source.is_dir():
        return source, None
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    target = scratch/digest
    with zipfile.ZipFile(source) as archive:
        if archive.testzip() is not None:
            raise ValueError(f'CRC failure: {source}')
        for name in archive.namelist():
            path = PurePosixPath(name)
            if path.is_absolute() or '..' in path.parts or '\\' in name:
                raise ValueError(f'Unsafe ZIP member in {source}: {name}')
        archive.extractall(target)
    return target, digest


def folds(root):
    for result in sorted(root.glob('*/*/*/*/fold_*/result.json')):
        folder = result.parent
        resources = folder/'resources.json'
        if resources.is_file() and g.read(resources)['exit_code'] == 0:
            yield folder.relative_to(root).as_posix(), folder


def merge(sources, output):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        scratch = Path(directory)
        staged = scratch/'merged'
        staged.mkdir()
        manifest, provenance, seen = None, {}, {}
        for source in sources:
            root, archive_sha = unpack(source, scratch)
            current = g.read(root/'manifest.json')
            platform = current.pop('platform')
            if manifest is None:
                manifest = current
            elif current != manifest:
                raise ValueError(f'Different code, inputs or packages: {source}')
            for key, folder in folds(root):
                files = {p.name: g.digest(p) for p in folder.iterdir() if p.is_file()}
                result = g.read(folder/'result.json')
                if g.digest(folder/'predictions.csv.gz') != result['predictions_sha256']:
                    raise ValueError(f'Prediction hash mismatch: {source} {key}')
                if key in seen:
                    if seen[key] != files:
                        raise ValueError(f'Conflicting duplicate fold: {key}')
                    continue
                seen[key] = files
                shutil.copytree(folder, staged/key)
                provenance[key] = dict(source=source.name, archive_sha256=archive_sha, platform=platform)
        if manifest is None:
            raise ValueError('No sources')
        g.save(staged/'manifest.json', manifest)
        g.save(staged/'session_provenance.json', provenance)
        staged.rename(output)
    print(f'Merged {len(seen)} completed folds from {len(sources)} sources')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('sources', nargs='+', type=Path)
    args = parser.parse_args()
    merge(args.sources, args.output)
