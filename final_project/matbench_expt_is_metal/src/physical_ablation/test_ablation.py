import tempfile
import unittest
from pathlib import Path

import numpy as np

import spec


class FeatureAblationChecks(unittest.TestCase):
    def test_feature_masks_preserve_original_values_and_order(self):
        ids,x,y,split,names,parsed=spec.identity()
        masks=spec.masks(parsed)
        self.assertEqual(len(ids),4921)
        self.assertEqual(tuple(x.shape),(4921,132))
        self.assertTrue(np.array_equal(masks['A'],np.arange(132)))
        self.assertEqual({k:len(v) for k,v in masks.items()},spec.DIMENSIONS)
        for group,keep in masks.items():
            self.assertEqual(keep.tolist(),sorted(keep.tolist()))
            self.assertTrue(np.isfinite(x[:,keep]).all())
            self.assertEqual({parsed[i][1] for i in range(132) if i not in set(keep)},set(spec.REMOVED[group]))
        self.assertTrue(set(spec.REMOVED['C']).isdisjoint(spec.REMOVED['D']))
        self.assertTrue(all(len([g for g,p in spec.REMOVED.items() if prop in p])<=1 for _,prop in parsed))

    def test_description_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as root:
            output=Path(root)/'description'
            spec.describe(output)
            with self.assertRaises(FileExistsError):
                spec.describe(output)


    def test_shards_partition_all_jobs(self):
        import train
        everything=list(train.jobs())
        self.assertEqual(len(everything),360)
        assigned=[j for f in train.SHARDS.values() for j in train.jobs(**f)]
        self.assertEqual(len(assigned),len(set(assigned)))
        self.assertEqual(set(assigned),set(everything))
        self.assertEqual({k:len(list(train.jobs(**f))) for k,f in train.SHARDS.items()},
                         {'rf':180,**{k:30 for k in train.SHARDS if k!='rf'}})

    def test_merge_dedups_and_refuses_conflicts(self):
        import json,merge
        def shard(root,platform,probability='0.5',manifest_extra=None):
            folder=root/'official/rf/B/5910/fold_0'
            folder.mkdir(parents=True)
            pred=folder/'predictions.csv.gz'
            pred.write_bytes(probability.encode())
            (folder/'result.json').write_text(json.dumps(dict(predictions_sha256=spec.grouped.digest(pred))))
            (folder/'resources.json').write_text(json.dumps(dict(exit_code=0)))
            failed=root/'official/rf/B/5910/fold_1'
            failed.mkdir(parents=True)
            (failed/'resources.json').write_text(json.dumps(dict(exit_code=-9)))
            (root/'manifest.json').write_text(json.dumps(dict(code='x',platform=platform,**(manifest_extra or {}))))
            return root
        with tempfile.TemporaryDirectory() as t:
            t=Path(t)
            a,b=shard(t/'a','colab-gpu'),shard(t/'b','colab-cpu')
            merge.merge([a,b],t/'ok')
            self.assertEqual(json.loads((t/'ok/manifest.json').read_text()),dict(code='x'))
            self.assertEqual(sorted(json.loads((t/'ok/session_provenance.json').read_text())),
                             ['official/rf/B/5910/fold_0'])
            with self.assertRaises(ValueError):
                merge.merge([a,shard(t/'c','colab-cpu','0.6')],t/'conflict')
            with self.assertRaises(ValueError):
                merge.merge([a,shard(t/'d','colab-cpu',manifest_extra=dict(extra=1))],t/'manifest')
            self.assertFalse((t/'conflict').exists() or (t/'manifest').exists())

    def test_colab_source_is_hashed_and_credential_free(self):
        import hashlib,json,zipfile,prepare_colab
        with tempfile.TemporaryDirectory() as t:
            out=Path(t)/'src.zip'
            prepare_colab.package(out)
            with zipfile.ZipFile(out) as z:
                records=json.loads(z.read('.comparison_source.json'))
                self.assertEqual(set(z.namelist()),set(records)|{'.comparison_source.json'})
                for name,digest in records.items():
                    self.assertEqual(hashlib.sha256(z.read(name)).hexdigest(),digest)
                    self.assertNotRegex(name,r'(^|/)\.env|token|secret|credential')
                self.assertIn('final_project/matbench_expt_is_metal/src/physical_ablation/train.py',records)


if __name__=='__main__':
    unittest.main()
