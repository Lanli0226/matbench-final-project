"""Package only the committed, hash-verified inputs needed by the private Colab repo."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[4]
NOTEBOOK = 'final_project/matbench_expt_is_metal/analyses/classifier_comparison_colab.ipynb'


def prepare(output):
    notebook = json.loads((ROOT/NOTEBOOK).read_text(encoding='utf-8'))
    setup = ''.join(notebook['cells'][1]['source'])
    line = next(s for s in setup.splitlines() if s.startswith('EXPECTED = '))
    expected = ast.literal_eval(line.removeprefix('EXPECTED = '))
    tracked = subprocess.check_output(['git','diff','HEAD','--name-only','--',NOTEBOOK,*expected], cwd=ROOT, text=True)
    if tracked.strip():
        raise ValueError('Commit the selected sources before packaging: '+tracked)
    for name, digest in expected.items():
        path = (ROOT/name).resolve()
        if not path.is_relative_to(ROOT) or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError('Input differs from notebook preregistration: '+name)
    manifest = dict(git_commit=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
                    files=expected, transport='minimal verified source archive; no git credentials')
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for name in (*expected, NOTEBOOK):
            archive.write(ROOT/name, name)
        archive.writestr('.comparison_source.json', json.dumps(manifest, indent=2))
    print(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    prepare(parser.parse_args().output)
