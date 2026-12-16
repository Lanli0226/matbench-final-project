"""Build the credential-free source ZIP that every issue #4 Colab shard uploads."""
import argparse
import json
import zipfile
from pathlib import Path

import spec

g = spec.grouped


def package(output):
    spec.identity()  # refuse to pack if inputs, split or schema drifted
    task = g.TASK
    files = [*g.INPUTS, g.SPLITS, g.HERE/'spec.py',
             *sorted(spec.HERE.glob('*.py')),
             task/'src/classifier_comparison/run.py',
             *(task/'environments/classifier_comparison'/n for n in ('pyproject.toml', 'uv.lock')),
             task/'reports/physical_feature_ablation_protocol.md',
             *sorted((task/'runs/physical_ablation/preregistered').glob('*'))]
    records = {p.relative_to(g.ROOT).as_posix(): g.digest(p) for p in files}
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for name in records:
            z.write(g.ROOT/name, name)
        z.writestr('.comparison_source.json', json.dumps(records, sort_keys=True))
    print(f'Packed {len(records)} files; SHA256 {g.digest(output)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    package(parser.parse_args().output)
