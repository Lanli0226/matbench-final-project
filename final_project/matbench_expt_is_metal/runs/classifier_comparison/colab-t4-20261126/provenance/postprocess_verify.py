"""Independently validate saved predictions and report only complete comparisons."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import metrics

TASK = Path(__file__).resolve().parents[2]
ROOT = next(p for p in TASK.parents if (p / '.git').exists() or (p / '.comparison_source.json').exists())
MODELS = ('rf', 'catboost', 'tabicl', 'tabpfn')
SEEDS = (5910, 5911, 5912)
FIELDS = ('ba', 'auc', 'accuracy', 'f1', 'ap', 'mcc', 'brier')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def recompute(y, p):
    hard = p > .5
    tn, fp, fn, tp = metrics.confusion_matrix(y, hard, labels=[0, 1]).ravel()
    return dict(ba=(tp/(tp+fn)+tn/(tn+fp))/2,
                auc=metrics.roc_auc_score(y, p), accuracy=np.mean(y == hard),
                f1=metrics.f1_score(y, hard), ap=metrics.average_precision_score(y, p),
                mcc=metrics.matthews_corrcoef(y, hard), brier=np.mean((y-p)**2),
                confusion=[[int(tn), int(fp)], [int(fn), int(tp)]])


def validate_frame(frame, test_ids, labels):
    if (list(frame.columns) != ['id', 'target', 'probability'] or frame.id.duplicated().any()
            or list(frame.id) != test_ids):
        raise ValueError('Prediction IDs/order differ from official test fold')
    y, p = frame.target.to_numpy(), frame.probability.to_numpy()
    if (not np.array_equal(y, [labels[k] for k in test_ids]) or not np.isfinite(p).all()
            or np.any((p < 0) | (p > 1))):
        raise ValueError('Invalid targets or probabilities')
    return recompute(y, p)


def verify(output):
    raw_path = ROOT/'downloads/matbench/matbench_expt_is_metal.json.gz'
    split_path = ROOT/'matbench/matbench_v0.1_validation.json'
    if digest(raw_path) != '8f2a4f9bacdcbc5c2c73615629ee7986f09d39bed40ba7db52b61b2889730887':
        raise ValueError('Original data hash mismatch')
    if digest(split_path) != '94c17bc3dac32c67d33d69289927a5fec174497e74bbc47293e23d3d147e9a6d':
        raise ValueError('Official split hash mismatch')
    manifest_path = output/'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if digest(output/'provenance/run.py') != manifest['source_sha256']:
            raise ValueError('Execution source provenance changed')
    with gzip.open(ROOT/'downloads/matbench/matbench_expt_is_metal.json.gz', 'rt') as stream:
        raw = json.load(stream)['data']
    labels = {f'mb-expt-is-metal-{i+1:04d}': int(row[1]) for i, row in enumerate(raw)}
    splits = json.loads((ROOT/'matbench/matbench_v0.1_validation.json').read_text())['splits']['matbench_expt_is_metal']
    rows = []
    for name in MODELS:
        model_manifest = output/name/'source_manifest.json'
        if model_manifest.exists():
            source = json.loads(model_manifest.read_text())
            if digest(output/name/'provenance/run.py') != source['source_sha256']:
                raise ValueError(f'Model-specific execution provenance changed: {name}')
        for seed in SEEDS:
            for fold in splits:
                folder = output/name/str(seed)/fold
                path = folder/'metrics.json'
                if not path.exists():
                    continue
                if not (folder/'resources.json').exists():
                    continue  # Worker/supervisor may still be finalizing this fold in a live snapshot.
                saved = json.loads(path.read_text())
                if (saved['model'], saved['seed'], saved['fold']) != (name, seed, fold):
                    raise ValueError(f'Metadata mismatch: {path}')
                pred = folder/'predictions.csv.gz'
                if digest(pred) != saved['predictions_sha256']:
                    raise ValueError(f'Prediction hash mismatch: {pred}')
                values = validate_frame(pd.read_csv(pred), splits[fold]['test'], labels)
                for field in FIELDS:
                    # Legacy TFM CSV/metric exports used float32; preserve them and bound only Brier rounding.
                    tolerance = float(np.finfo(np.float32).eps) if field == 'brier' else 1e-12
                    if not np.isclose(values[field], saved[field], atol=tolerance, rtol=0):
                        raise ValueError(f'Metric mismatch: {path}: {field}')
                if values['confusion'] != saved['confusion']:
                    raise ValueError('Confusion matrix mismatch')
                resources = json.loads((folder/'resources.json').read_text())
                if resources['exit_code'] != 0:
                    raise ValueError('Prediction belongs to unsuccessful worker')
                rows.append(dict(model=name, seed=seed, fold=fold,
                                 **{k: float(values[k]) for k in FIELDS},
                                 brier_saved_absolute_error=abs(float(values['brier'])-saved['brier']),
                                 fit_seconds=saved['fit_seconds'], predict_seconds=saved['predict_seconds'],
                                 peak_rss_gib=resources['peak_rss_bytes']/1024**3,
                                 torch_peak_vram_gib=saved.get('torch_peak_vram_bytes', 0)/1024**3))
    table = pd.DataFrame(rows)
    table.to_csv(output/'verified_folds.csv', index=False)
    summary = []
    lines = ['# 原有 Magpie 特徵：固定分類器比較', '',
             '本表由逐折預測獨立驗算。完整模型需 3 seeds × 官方 5 folds；缺折不列總分。', '',
             '| 模型 | 已驗證折／15 | BA：seed 平均 ± 樣本 SD | probability AUC |',
             '|---|---:|---:|---:|']
    for name in MODELS:
        data = table[table.model == name] if len(table) else table
        if len(data) != 15:
            lines.append(f'| {name} | {len(data)} | 未完成 | 未完成 |')
            continue
        per_seed = data.groupby('seed')[list(FIELDS)].mean()
        row = dict(model=name, folds=15, seeds=3)
        for field in FIELDS:
            row[field+'_mean'] = float(per_seed[field].mean())
            row[field+'_seed_sd'] = float(per_seed[field].std(ddof=1))
            row[field+'_fold_sd_mean'] = float(data.groupby('seed')[field].std(ddof=1).mean())
        if name != 'rf' and len(table[table.model == 'rf']) == 15:
            rf = table[table.model == 'rf'].groupby('seed').ba.mean()
            delta = per_seed.ba-rf
            row['paired_ba_delta_mean'] = float(delta.mean())
            row['paired_ba_delta_seed_sd'] = float(delta.std(ddof=1))
        summary.append(row)
        lines.append(f'| {name} | 15 | {row["ba_mean"]:.6f} ± {row["ba_seed_sd"]:.6f} | '
                     f'{row["auc_mean"]:.6f} ± {row["auc_seed_sd"]:.6f} |')
    (output/'verified_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    lines += ['', '跨種子 SD 與五折 SD 分開保存在 verified_summary.json；全部指標與資源紀錄見 verified_folds.csv。',
              'Brier 以保存機率重新用 float64 計算；舊 TFM float32 指標核對容差為一個 float32 epsilon（約 1.19e-7），逐折誤差另列。其餘指標容差 1e-12。',
              '這是固定分類器的探索性比較，測試折已被本專題先前實驗查看；不可宣稱全新保留測試集。',
              'TFM 使用外部預訓練權重，沒有新增材料資料；與從零擬合的 RF／CatBoost 預訓練成本不同。',
              '沒有根據測試分數選模型、種子、閾值、超參數；不以三個種子的微小差異宣稱顯著改善。',
              'TabICL 的 132 欄超過作者預訓練欄數 2–100；T4 資源不足時記為受阻，不縮減樣本或特徵。',
              '人工智慧工具：OpenAI Codex 協助程式、資料核對與報告；訓練成績以保存的逐筆預測為準。', '']
    if (output/'status.json').exists():
        lines += ['執行狀態：', '```json', (output/'status.json').read_text(), '```', '']
    (output/'report.md').write_text('\n'.join(lines), encoding='utf-8')
    if summary:
        os.environ['MPLBACKEND'] = 'Agg'  # Colab's inherited inline backend is absent in the isolated environment.
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.errorbar([r['model'] for r in summary], [r['ba_mean'] for r in summary],
                    yerr=[r['ba_seed_sd'] for r in summary], fmt='o', capsize=6)
        best = max(summary, key=lambda row: row['ba_mean'])['model']
        ax.set(title=f'{best} has the highest observed mean BA',
               ylabel='Balanced accuracy (mean ± seed SD, n=3)', xlabel='Classifier')
        ax.title.set_fontsize(16)
        ax.yaxis.label.set_fontsize(13)
        ax.xaxis.label.set_fontsize(13)
        ax.tick_params(labelsize=12)
        ax.grid(axis='y', alpha=.3)
        fig.tight_layout()
        fig.savefig(output/'comparison.png', dpi=180)
        plt.close(fig)
    inventory = {p.relative_to(output).as_posix(): digest(p) for p in sorted(output.rglob('*'))
                 if p.is_file() and p.name != 'artifact_hashes.json' and not p.name.endswith('.partial')}
    (output/'artifact_hashes.json').write_text(json.dumps(inventory, indent=2)+'\n')
    print(f'Independently verified {len(rows)} folds; {len(summary)} complete models', flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check-inventory', action='store_true')
    args = parser.parse_args()
    if args.check_inventory:
        inventory = json.loads((args.output/'artifact_hashes.json').read_text())
        for name, expected in inventory.items():
            path = (args.output/name.replace('\\', '/')).resolve()
            if not path.is_relative_to(args.output.resolve()) or digest(path) != expected:
                raise ValueError(f'Artifact inventory mismatch: {name}')
    verify(args.output)
