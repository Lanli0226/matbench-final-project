"""Smoke-test the notebook's upload cell through the imports, without Colab."""
import argparse
import ast
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

NOTEBOOK = Path(__file__).resolve().parents[1] / 'analyses/issue10_improvement_colab.ipynb'


def check_bootstrap(archive, notebook):
    payload = archive.read_bytes()
    code = next(''.join(cell['source']) for cell in notebook['cells']
                if cell['cell_type'] == 'code' and 'files.upload()' in ''.join(cell['source']))
    tree = ast.parse(code)
    def assignment_index(name):
        for i, node in enumerate(tree.body):
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == name for target in node.targets
            ):
                return i
        raise AssertionError(f'Missing assignment in upload cell: {name}')

    source = tree.body[assignment_index('source_sha')]
    source.value = ast.copy_location(ast.Constant(hashlib.sha256(payload).hexdigest()), source.value)
    tree.body = tree.body[:assignment_index('work')]
    make_temp = tempfile.mkdtemp
    with tempfile.TemporaryDirectory() as directory, patch.object(sys, 'path', sys.path[:]), patch.dict(sys.modules):
        sys.modules.pop('transfer', None)
        sys.modules.pop('run_colab', None)
        scope = {'files': SimpleNamespace(upload=lambda: {archive.name: payload})}
        with patch('tempfile.mkdtemp', side_effect=lambda prefix, dir: make_temp(prefix=prefix, dir=directory)):
            exec(compile(tree, str(NOTEBOOK), 'exec'), scope)
        transfer = sys.modules['transfer']
        assert transfer.ROOT == scope['bootstrap'], 'Notebook unpacked the bootstrap outside the repository layout'
        assert callable(scope['run'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_zip', type=Path)
    args = parser.parse_args()
    check_bootstrap(args.source_zip, json.loads(NOTEBOOK.read_text(encoding='utf-8')))
    print('Verified notebook bootstrap and repository root')

