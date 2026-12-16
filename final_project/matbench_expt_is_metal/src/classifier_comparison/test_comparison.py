"""Boundary checks; no training or additional material data."""
import unittest
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
import run
import verify


class ComparisonChecks(unittest.TestCase):
    def test_original_data(self):
        ids, x, y, folds = run.inputs()
        self.assertEqual(x.shape, (4921, 132))
        self.assertEqual(int(y.sum()), 2451)
        self.assertEqual(len(folds), 5)

    def test_threshold_and_independent_metrics(self):
        y, p = np.array([0, 0, 1, 1]), np.array([0, .5, .5, 1.])
        a, b = run.score(y, p), verify.recompute(y, p)
        self.assertEqual(a['confusion'], [[2, 0], [1, 1]])
        for field in verify.FIELDS:
            self.assertAlmostEqual(a[field], b[field], places=12)
        for bad in ([0, np.nan, 0, 1], [0, -.1, 1, 1], [0, 1]):
            with self.assertRaises(ValueError):
                run.score(y, np.array(bad))

    def test_alignment_and_label_tampering(self):
        frame = pd.DataFrame(dict(id=['a', 'b'], target=[0, 1], probability=[.2, .8]))
        verify.validate_frame(frame, ['a', 'b'], dict(a=0, b=1))
        for bad in (frame.iloc[::-1], frame.assign(target=[1, 0]), frame.assign(id=['a', 'a'])):
            with self.assertRaises(ValueError):
                verify.validate_frame(bad, ['a', 'b'], dict(a=0, b=1))

    def test_fixed_rf(self):
        params = run.factory('rf', 5910).get_params()
        self.assertEqual((params['n_estimators'], params['max_features'], params['random_state']), (500, 11, 5910))

    def test_tabpfn_cache_path_string(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory)/'tabpfn-v3.5-20260909.safetensors'
            checkpoint.write_bytes(b'test checkpoint path handling only')
            factory = SimpleNamespace(create_default_for_version=lambda version, **kw: SimpleNamespace(**kw))
            modules = {
                'torch': SimpleNamespace(set_num_threads=lambda n: None, float32='float32',
                                         cuda=SimpleNamespace(is_available=lambda: True)),
                'tabpfn': SimpleNamespace(TabPFNClassifier=factory),
                'tabpfn.constants': SimpleNamespace(ModelVersion=SimpleNamespace(V3_5='v3.5')),
                'tabpfn.browser_auth': SimpleNamespace(get_cached_token=lambda: 'test-only'),
                'tabpfn.model_loading': SimpleNamespace(prepend_cache_path=lambda name: str(checkpoint),
                                                       download_model=lambda *args, **kw: 'ok'),
            }
            with patch.dict('sys.modules', modules):
                with patch.object(run, 'TABPFN_SHA', run.sha(checkpoint)):
                    model = run.factory('tabpfn', 5910)
                with patch.object(run, 'TABPFN_SHA', 'wrong-checkpoint'):
                    with self.assertRaisesRegex(ValueError, 'weight hash mismatch'):
                        run.factory('tabpfn', 5910)
            self.assertEqual(model.model_path, checkpoint)
            self.assertEqual(model.n_estimators, 8)
            self.assertEqual(model.comparison_weights['sha256'], run.sha(checkpoint))

    def test_notebook_code(self):
        notebook = json.loads((run.TASK/'analyses/classifier_comparison_colab.ipynb').read_text(encoding='utf-8'))
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), '<notebook>', 'exec')

    def test_inventory_uses_portable_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output/'nested').mkdir()
            (output/'nested/evidence.txt').write_text('inventory boundary check')
            verify.verify(output)
            inventory = json.loads((output/'artifact_hashes.json').read_text())
            self.assertIn('nested/evidence.txt', inventory)
            self.assertTrue(all('\\' not in name for name in inventory))

    def test_deadline_prevents_workers(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(output=Path(directory), deadline=1)
            def output(command, **kwargs):
                return 'Tesla T4, 14913' if command[0] == 'nvidia-smi' else 'test-commit'
            memory = SimpleNamespace(virtual_memory=lambda: SimpleNamespace(available=16*1024**3))
            with patch.dict('sys.modules', {'psutil': memory}), \
                    patch.object(run.subprocess, 'check_output', side_effect=output), \
                    patch.object(run.subprocess, 'Popen') as launch:
                run.supervise(args)
                launch.assert_not_called()
            status = json.loads((args.output/'status.json').read_text())
            self.assertEqual(status, {name: 'budget_exhausted' for name in run.MODELS})


if __name__ == '__main__':
    unittest.main()
