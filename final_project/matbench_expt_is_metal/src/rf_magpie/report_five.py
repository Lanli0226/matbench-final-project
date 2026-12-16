"""Produce per-stage and combined reports for the verified five-stage plan."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TASK_ROOT = Path(__file__).resolve().parents[2]
NAMES = {1:"threshold",2:"leaf_size",3:"max_features",4:"correlation_pruning",5:"extra_trees"}
TITLES = {1:"內層選門檻能否改善 RF 分類決策？",2:"葉節點至少 5 筆能否改善泛化？",3:"每次多看候選特徵是否有幫助？",4:"訓練內去除相關特徵是否有幫助？",5:"同預算 ExtraTrees 能否改善原 RF？"}
CHANGES = {1:"固定門檻0.5 → 外折訓練內三折OOF選門檻；機率不變",2:"min_samples_leaf：1 → 5",3:"max_features：11 → 32",4:"原132欄 → 訓練內abs(Pearson r)≥0.95去冗餘；候選數固定11",5:"RF → ExtraTrees；共同參數完全相同，含bootstrap=True"}


def conclusion(summary):
    if summary["descriptive_tie"]:
        return "差異落在配對差的折間波動內，依事前規則視為平手。"
    if summary["paired_ba_mean"]>0:
        return "平均 BA 改善，超過事前描述性誤差門檻；不是統計顯著性或獨立外推證據。"
    return "平均 BA 退步，超過事前描述性誤差門檻；目前不支持此修改。"


def report(output, stages):
    output=output.resolve()
    reports=TASK_ROOT/"reports"
    reports.mkdir(exist_ok=True)
    figures=TASK_ROOT/"analyses/figures/rf_optimization"/output.name
    figures.mkdir(parents=True,exist_ok=True)
    summaries={}
    for stage in stages:
        stage_root=output/f"stage_{stage:02d}_{NAMES[stage]}"
        checked=json.loads((stage_root/"verification.json").read_text(encoding="utf-8"))
        if not checked["verified"]:
            raise ValueError("Stage verification must pass before reporting")
        summary=json.loads((stage_root/"summary.json").read_text(encoding="utf-8"))
        summaries[stage]=summary
        suffix="" if output.name=="official-fivefold" else "-"+output.name
        path=reports/f"rf_optimization_stage_{stage:02d}{suffix}.md"

        def link(target):
            return Path(os.path.relpath(target,path.parent)).as_posix()

        metric_table=["| 指標 | A：原RF均值 ± 跨種子SD | B：本階段均值 ± 跨種子SD | B−A：均值 ± 跨種子SD（百分點） |","|---|---:|---:|---:|"]
        for key in ["balanced_accuracy","roc_auc","accuracy","f1"]:
            a,b=summary["mean"]["A"][key],summary["mean"]["B"][key]
            sa,sb=summary["seed_mean_std_ddof0"]["A"][key],summary["seed_mean_std_ddof0"]["B"][key]
            delta=[v["B"][key]-v["A"][key] for v in summary["per_seed_means"].values()]
            metric_table.append(f'| {key} | {a:.6f} ± {sa:.6f} | {b:.6f} ± {sb:.6f} | {100*(b-a):+.3f} ± {100*np.std(delta,ddof=0):.3f} |')
        fold_table=["| Fold | A平均BA | B平均BA | 配對差 ± 跨種子SD（百分點） |","|---|---:|---:|---:|"]
        for fold in range(5):
            rows=[r for r in summary["folds"] if r["fold"]==f"fold_{fold}"]
            a=np.mean([r["A"]["balanced_accuracy"] for r in rows])
            b=np.mean([r["B"]["balanced_accuracy"] for r in rows])
            sd=np.std([r["delta_B_minus_A"]["balanced_accuracy"] for r in rows],ddof=0)
            fold_table.append(f'| fold_{fold} | {a:.6f} | {b:.6f} | {100*(b-a):+.3f} ± {100*sd:.3f} |')
        if stage==1:
            selected=Counter(r["threshold_B"] for r in summary["folds"])
            detail='15個種子／fold選出的門檻分布：'+ '、'.join(f'{t:.2f}：{n}次' for t,n in sorted(selected.items()))+'。門檻僅依內層OOF的BA決定，沒有讀外層測試真值。A/B使用完全相同的測試機率，所以ROC AUC必須一致；這不是提升排序能力的實驗。'
        elif stage==2:
            detail='較大葉節點限制局部切分的細緻度，可能減少噪聲擬合，也可能漏掉稀有材料的規則。本輪只測1→5，沒有驗證哪個機制造成差距，也沒有事後搜尋其他值。'
        elif stage==3:
            detail='增加每次分裂可搜尋的特徵，可能找到更強的分裂，也可能增加樹之間相關性與耗時。這些是方法解釋，不是已完成的機制消融；本輪只有11→32。'
        elif stage==4:
            sizes=[r["features_B"] for r in summary["folds"]]
            detail=f'各折保留 {min(sizes)}–{max(sizes)} 欄。相關係數只由外折訓練資料計算，依原欄位順序去除與已保留欄高度相關者；不使用標籤。常數欄按事前規格保留。RF的候選數仍固定11，不讓sqrt隨維度改變。保留清單存於各折metrics.json。'
        else:
            detail='ExtraTrees以更隨機的切分門檻形成樹。為隔離模型類型，本輪明確保留bootstrap=True，而非沿用ExtraTrees預設False；所有共同參數與500棵樹的預算一致。未再調整ExtraTrees的其他參數。'
        recalls={}
        for arm in ["A","B"]:
            seed_recalls=[]
            for seed in [5910,5911,5912]:
                values=[]
                for row in summary["folds"]:
                    if row["seed"]==seed:
                        cm=np.array(row[arm]["confusion_matrix"])
                        values.append([cm[0,0]/cm[0].sum(),cm[1,1]/cm[1].sum()])
                seed_recalls.append(np.mean(values,axis=0))
            recalls[arm]=np.mean(seed_recalls,axis=0)
        text=f'''# 階段 {stage}：{TITLES[stage]}

日期：2026-11-26。**{conclusion(summary)}**

## 唯一變因與固定控制

{CHANGES[stage]}。本階段獨立比較原RF，不接續前一階段的測試最佳設定。沿用原4,921筆、132欄起始矩陣、官方五折、種子5910／5911／5912、500棵樹、2 jobs，沒有外部材料資料。[事前五階段計畫]({link(reports/'rf_optimization_plan.md')})。

{detail}

## 結果與誤差

{chr(10).join(metric_table)}

每個種子先取五折指標的算術平均，±為三種子均值的母體SD（ddof=0），不是信賴區間。非金屬召回率 A／B 為 {recalls['A'][0]:.6f}／{recalls['B'][0]:.6f}；金屬召回率 A／B 為 {recalls['A'][1]:.6f}／{recalls['B'][1]:.6f}，同樣先取折平均再取種子平均。

{chr(10).join(fold_table)}

逐折先跨種子平均的BA差：均值 **{100*summary['paired_ba_mean']:+.3f} 個百分點**，折間樣本SD（ddof=1）為 **{100*summary['paired_ba_fold_sd_ddof1']:.3f} 個百分點**。事前規則為均值絕對值不超過此SD即視為平手。{conclusion(summary)} 五折訓練集重疊、種子共用資料，此規則不等於正式統計檢定。

## 已驗證與限制

[獨立驗算]({link(stage_root/'verification.json')})重讀官方原始標籤、切分及15份配對預測；核對全部3×4,921筆材料、指標、門檻／保留欄位、混淆矩陣、種子統計與配對差。原基準矩陣及15份預測雜湊不變；階段1另核對每個內層train／validation ID皆屬外折訓練集，且依保存的OOF機率重選門檻。

[逐折結果]({link(stage_root/'summary.json')})、[預測與選擇紀錄]({link(stage_root)})、[完整事件]({link(output/'events.jsonl')})。本階段新增擬合數為 {45 if stage==1 else 15}；A重用既有已實際訓練的固定基準。模型與搜尋預算差異有記錄，不把固定消融聲稱為完整調參後的排行榜競賽。

官方測試集已被前期研究使用，本輪為探索性固定消融，沒有全新保留測試或化學系統外推。不可依這五個外測結果自動串接最好的門檻、葉節點、特徵數與模型；組合方案需另立只在訓練／驗證資料內選擇的規格。

重跑指令見[任務README]({link(TASK_ROOT/'README.md')})。OpenAI Codex協助規格、實作、執行、驗算與報告。版本交付依使用者後續指示建立新分支，不推送trent。
'''
        path.write_text(text,encoding="utf-8")
        print(f'Report stage {stage}: {path}')
    if stages!=list(NAMES):
        return
    checked=json.loads((output/'verification.json').read_text(encoding='utf-8'))
    assert checked['verified']
    suffix="" if output.name=="official-fivefold" else "-"+output.name
    path=reports/f"rf_optimization_summary{suffix}.md"
    table=["| 階段 | BA：跨種子均值 ± SD | AUC：跨種子均值 ± SD | BA配對差 ± 折間SD（百分點） | 事前判讀 |","|---|---:|---:|---:|---|"]
    reference=summaries[1]
    table.append(f'| 原RF基準 | {reference["mean"]["A"]["balanced_accuracy"]:.6f} ± {reference["seed_mean_std_ddof0"]["A"]["balanced_accuracy"]:.6f} | {reference["mean"]["A"]["roc_auc"]:.6f} ± {reference["seed_mean_std_ddof0"]["A"]["roc_auc"]:.6f} | — | 已驗算基準 |')
    for stage,summary in summaries.items():
        verdict="平手" if summary['descriptive_tie'] else "改善方向" if summary['paired_ba_mean']>0 else "退步方向"
        table.append(f'| [{stage}．{NAMES[stage]}](rf_optimization_stage_{stage:02d}{suffix}.md) | {summary["mean"]["B"]["balanced_accuracy"]:.6f} ± {summary["seed_mean_std_ddof0"]["B"]["balanced_accuracy"]:.6f} | {summary["mean"]["B"]["roc_auc"]:.6f} ± {summary["seed_mean_std_ddof0"]["B"]["roc_auc"]:.6f} | {100*summary["paired_ba_mean"]:+.3f} ± {100*summary["paired_ba_fold_sd_ddof1"]:.3f} | {verdict} |')
    plt.rcParams.update({'font.size':10,'figure.dpi':120})
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    x=np.arange(1,6)
    delta=np.array([100*summaries[i]['paired_ba_mean'] for i in x])
    spread=np.array([100*summaries[i]['paired_ba_fold_sd_ddof1'] for i in x])
    axes[0].errorbar(x,delta,yerr=spread,fmt='o',capsize=5)
    axes[0].axhline(0,color='black',linewidth=1)
    axes[0].set(xticks=x,xticklabels=['Threshold','Leaf=5','mtry=32','Pruning','ExtraTrees'],ylabel='BA(B)-BA(A) [percentage points]',title='Paired fold mean +/- fold SD; not confidence intervals')
    auc_delta=[];auc_sd=[]
    for stage in x:
        values=[100*(row['B']['roc_auc']-row['A']['roc_auc']) for row in summaries[stage]['per_seed_means'].values()]
        auc_delta.append(np.mean(values));auc_sd.append(np.std(values,ddof=0))
    axes[1].errorbar(x,auc_delta,yerr=auc_sd,fmt='o',capsize=5)
    axes[1].axhline(0,color='black',linewidth=1)
    axes[1].set(xticks=x,xticklabels=['Threshold','Leaf=5','mtry=32','Pruning','ExtraTrees'],ylabel='ROC AUC(B)-ROC AUC(A) [percentage points]',title='Mean +/- SD across three seed-level fold means')
    axes[0].tick_params(axis='x',rotation=25);axes[1].tick_params(axis='x',rotation=25)
    fig.savefig(figures/'five_stage_comparison.png',dpi=160)
    plt.close(fig)
    image=Path(os.path.relpath(figures/'five_stage_comparison.png',path.parent)).as_posix()
    evidence=Path(os.path.relpath(output,path.parent)).as_posix()
    text=f'''# RF 五階段優化：完成結果與限制

日期：2026-11-26。五個固定方案已依序完成，原4,921筆資料、原132欄起始特徵、官方五折與三種子全數保留。**新增105次擬合**（45次內層門檻選擇＋60次固定方案訓練），原基準15次既有擬合結果重用，沒有依外層測試結果把設定串接。

## 原基準、重現與本組延伸

公開RF保存結果的BA為0.916659；本地現代環境重現為0.914490，版本與隨機狀態差異見[RF重現報告](rf_magpie-official-fivefold.md)。本輪只比較下列延伸與同一本地基準，不把歷史軟體環境差異混入改進效果。

{chr(10).join(table)}

BA／AUC欄的±是三個種子五折均值的母體SD（ddof=0）；BA配對差的±是每fold先跨種子平均後，五個差值的樣本SD（ddof=1）。兩種誤差不相同，均不是信賴區間。平均差絕對值不超過配對差折間SD就視為平手；超過時僅報探索性方向，不等同正式顯著性結論。

![五個獨立階段的配對差]({image})

## 如何使用這份結果

- 階段1只改分類決策，所以AUC不變；若BA改善，代表此內驗證門檻政策在本基準較合適，不代表模型排序能力變強。
- 階段2、3、4、5分別隔離葉節點、候選特徵數、相關性去冗餘及模型類型。各階段都有[事前固定規格](rf_optimization_plan.md)、獨立驗算與全部種子結果，沒有只留最好的一次。
- 表依原計畫順序呈現，不因外層分數自動決定最終部署模型。若要整合改動，下一個確認實驗應在外折訓練資料內選擇組合，並另報事前凍結的元素組合分組外推；本輪未執行整合或外推。

## 已驗證與尚未驗證

已核對原始標籤、每階段3×4,921筆測試覆蓋、全部OOF選門檻、內層切分互斥、訓練內特徵選擇、105次完成事件、指標與誤差，以及原基準檔案雜湊。完整證據位於 [run目錄]({evidence})，包含manifest、每折CSV、metrics、OOF與verification.json。

沒有新資料／新保留測試集，沒有宣稱完成正式統計等效檢定、全參數調優、參數組合部署或排行榜提交。這是已被團隊使用過的公開基準上的探索性單變因消融。

環境沿用本任務pyproject.toml／uv.lock，沒有新增套件；資料與程式指紋保存在provenance。重跑方式見[任務README](../README.md)。OpenAI Codex協助規格、執行、驗算與報告。完成後依使用者指示從trent建立新分支提交推送，不推送trent。
'''
    path.write_text(text,encoding='utf-8')
    print(f'Combined report: {path}')


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--stage',type=int,choices=list(NAMES))
    args=parser.parse_args()
    report(args.output,[args.stage] if args.stage else list(NAMES))
