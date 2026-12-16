"""Render Table 1 and figures from independently verified rows."""
import os

import numpy as np
import pandas as pd


def report(output, summary, pairs, paired_folds, data, count):
    os.environ['MPLBACKEND']='Agg'
    import matplotlib.pyplot as plt
    table=['# 元素集合互斥與調參基準比較','',
           f'已驗證 {count}/180 個外折。下表只列完整的 3 seeds × 5 folds。','',
           '| 切分 | 模型 | 內驗證 BA | 內驗證 AUC | 測試 BA | 測試 AUC | Brier |',
           '|---|---|---:|---:|---:|---:|---:|']
    metrics=('validation_ba','validation_auc','ba','auc','brier')
    for r in summary:
        cells=[f"{r[k+'_mean']:.6f} ± {r[k+'_seed_sd']:.6f}" for k in metrics]
        table.append('| '+' | '.join([r['protocol'],r['model'],*cells])+' |')
    table += ['', '± 為三個模型種子的樣本 SD。CSV 另列五折（各折先跨 seed 平均）的樣本 SD。',
              '', '| 切分 | 模型 | 對照 | ΔBA (pp) | ΔAUC |',
              '|---|---|---|---:|---:|']
    for r in pairs:
        table.append(f"| {r['protocol']} | {r['model']} | {r['baseline']} | "
                     f"{r['ba_pp_mean']:+.3f} ± {r['ba_pp_seed_sd']:.3f} | "
                     f"{r['auc_mean']:+.6f} ± {r['auc_seed_sd']:.6f} |")
    table += ['', '官方 → 分組的描述性變化（grouped 減 official）','']
    lookup={(r['protocol'],r['model']):r for r in summary}
    for (protocol,model),r in lookup.items():
        if protocol=='grouped' and ('official',model) in lookup:
            old=lookup['official',model]
            table.append(f"- {model} 的 BA 變化為 {100*(r['ba_mean']-old['ba_mean']):+.3f} pp，"
                         f"AUC 變化為 {r['auc_mean']-old['auc_mean']:+.6f}。")
    table += ['', '內驗證用於選模。兩種切分共用同一資料集，折與種子有重疊，SD 為描述性變異。',
              '分組測試隔離元素集合，同一元素仍可出現在不同集合。晶相與實驗條件無法由成分輸入判定。',
              '相同搜尋次數表示相同候選機會，實際成本受模型與裝置影響。TFM 使用預訓練權重，TabICL 的 132 欄超過報告列出的預訓練欄數。',
              'AI 使用：Codex 協助程式、實驗操作與報告，指標以逐筆資料獨立重算。','']
    (output/'report.md').write_text('\n'.join(table),encoding='utf-8')
    labels=[r['protocol']+'\n'+r['model'] for r in summary]
    fig, axes=plt.subplots(2,1,figsize=(14,8),layout='constrained')
    for ax,k in zip(axes,('ba','auc')):
        ax.errorbar(labels,[r[k+'_mean'] for r in summary],yerr=[r[k+'_seed_sd'] for r in summary],fmt='o',capsize=4)
        ax.set(ylabel=k.upper()+' (mean ± seed SD)')
        ax.grid(axis='y',alpha=.3)
    top=max(summary,key=lambda r:r['ba_mean'])
    fig.suptitle(f"Highest observed BA: {top['model']} ({top['protocol']})",fontsize=16)
    fig.savefig(output/'comparison.png',dpi=170)
    plt.close(fig)
    if paired_folds:
        dots=pd.DataFrame(paired_folds)
        dots=dots[(dots.model=='tabpfn') & (dots.baseline.isin(['rf','rf_tuned','catboost_tuned']))]
        if len(dots):
            fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
            for (p,b),g in dots.groupby(['protocol','baseline']):
                line=g.groupby('fold').ba_pp.mean()
                ax.plot(line.index,line.values,marker='o',label=f'{p} / {b}')
            ax.axhline(0,color='gray')
            ax.set(title='TabPFN BA gains vary by fold and baseline',xlabel='Outer fold',ylabel='Paired ΔBA (pp), averaged over seeds')
            ax.legend()
            fig.savefig(output/'paired.png',dpi=170)
            plt.close(fig)
    costs = data.assign(
        new_fit_seconds=data.fit_seconds.where(~data.outer_reused,0),
        new_predict_seconds=data.predict_seconds.where(~data.outer_reused,0),
        reused_fit_seconds=data.fit_seconds.where(data.outer_reused,0),
        reused_predict_seconds=data.predict_seconds.where(data.outer_reused,0),
    ).groupby(['protocol','model']).agg(
        result_count=('fold','size'), reused_outer_count=('outer_reused','sum'),
        inner_seconds=('inner_seconds','sum'),
        new_fit_seconds=('new_fit_seconds','sum'),new_predict_seconds=('new_predict_seconds','sum'),
        reused_fit_seconds=('reused_fit_seconds','sum'),reused_predict_seconds=('reused_predict_seconds','sum'),
        rss_peak_bytes=('rss_peak_bytes','max'),vram_peak_bytes=('vram_peak_bytes','max'))
    costs.to_csv(output/'costs.csv')
    full_cost = costs.loc[costs.result_count==15,['inner_seconds','new_fit_seconds','new_predict_seconds']]
    ax=full_cost.plot.bar(stacked=True,figsize=(13,6),title='New computation includes validation and any outer refit')
    ax.set(ylabel='Measured seconds over 15 outer jobs',xlabel='Protocol and model')
    ax.figure.tight_layout()
    ax.figure.savefig(output/'costs.png',dpi=170)
    plt.close(ax.figure)
