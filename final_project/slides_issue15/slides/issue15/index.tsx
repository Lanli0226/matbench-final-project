import type { Page, SlideMeta } from '@open-slide/core';
import React from 'react';
import './style.css';

export const meta: SlideMeta = { title: 'Matbench｜#15 TB 價電子特徵消融' };

export function Frame({ title = '實驗能隙 · Issue #15', n, children }:
  { title?: string; n: string; children: React.ReactNode }) {
  return <main className="i15">
    <header>PHYS 5910<span>{title}</span></header>
    <article>{children}</article>
    <footer>MATBENCH<span>{n}</span></footer>
  </main>;
}

const Question: Page = () => <Frame n="1">
  <p className="subject">TABPFN HURDLE</p>
  <h1>移除價電子特徵，<br />哪一個分支會受影響？</h1>
  <div className="rule" />
  <p className="intro">用同一批材料與相同的元素集合切分，比較零／正能隙分類與正值回歸的反應。</p>
</Frame>;

const Design: Page = () => <Frame n="2">
  <p className="subject">配對消融設計</p>
  <h2>每次只從一個分支移除 30 欄</h2>
  <table><thead><tr><th>組別</th><th>p · 零／正分類</th><th>r · 正值回歸</th></tr></thead><tbody>
    <tr><td>Full TB</td><td>132 欄</td><td>132 欄</td></tr>
    <tr><td>TB–C(p)</td><td>102 欄 · 重擬</td><td>逐筆重用</td></tr>
    <tr><td>TB–C(r)</td><td>逐筆重用</td><td>102 欄 · 重擬</td></tr>
  </tbody></table>
  <p className="caption">4,604 筆材料 · 3 組元素集合互斥切分 × 5 折 · 兩組同批共 30 次 fit</p>
  <p className="caption">沿用 #12 的折、模型種子、TabPFN 3.5 權重與 0.5 門檻。</p>
</Frame>;

const Gate: Page = () => <Frame n="3">
  <p className="subject">TB–C(p) 對 FULL TB</p>
  <h2>四項分類指標都落在預設等效界線內</h2>
  <p className="point">−0.0005</p>
  <p className="ci">Brier 差　95% 配對區間 [−0.0014, +0.0005]</p>
  <table><thead><tr><th>補充指標</th><th>95% 配對區間</th><th>事前界線</th></tr></thead><tbody>
    <tr><td>ROC-AUC</td><td>[−0.0002, +0.0013]</td><td>±0.01</td></tr>
    <tr><td>真零判正率</td><td>[−0.37, +0.29] 個百分點</td><td>±2 個百分點</td></tr>
    <tr><td>小正值判零率</td><td>[−0.35, +1.90] 個百分點</td><td>±2 個百分點</td></tr>
  </tbody></table>
</Frame>;

const Positive: Page = () => <Frame n="4">
  <p className="subject">TB–C(r) 對 FULL TB</p>
  <h2>正值回歸也落在事前等效界線內</h2>
  <p className="point">−0.0012 eV</p>
  <p className="ci">MAE(r) 差　95% 配對區間 [−0.0057, +0.0031] eV</p>
  <p className="intro">界線為 ±0.02 eV。評估涵蓋全部真實正能隙材料，包括被分類端歸零的樣本。</p>
  <p className="caption">Full 0.3801 eV → TB–C(r) 0.3789 eV，每組切分的正值分母為 2,154。</p>
</Frame>;

const Conclusion: Page = () => <Frame n="5">
  <p className="subject">整體能隙預測</p>
  <h2>兩組端到端 MAE 差的區間都跨零</h2>
  <table><thead><tr><th>組別</th><th>MAE（eV）</th><th>相對 Full 的差及 95% 區間（eV）</th></tr></thead><tbody>
    <tr><td>Full TB</td><td>0.3193</td><td>—</td></tr>
    <tr><td>TB–C(p)</td><td>0.3214</td><td>+0.0021 [−0.0042, +0.0082]</td></tr>
    <tr><td>TB–C(r)</td><td>0.3184</td><td>−0.0009 [−0.0029, +0.0011]</td></tr>
  </tbody></table>
  <p className="caption">10,000 次元素集合配對重抽，跨切分共用群組權重。結論限於既有資料、凍結模型與事前界線。</p>
</Frame>;

export default [Question, Design, Gate, Positive, Conclusion] satisfies Page[];

export const notes = [
  '資料來自 issue #15，結果詳見 final_project/matbench_expt_gap/reports/issue15_valence_results.md。用 #4 指定的價電子組檢驗兩支模型在實驗能隙資料上的影響。',
  'C 組是五個價電子填充性質的六種 Magpie 統計。同一個元素集合在不同切分使用同一 bootstrap 權重。兩組同批派送，未使用任一結果決定是否執行另一組。',
  'Brier 的事前等效界線是 ±0.005，AUC 是 ±0.01，兩個比例是 ±2 個百分點。小正值判零率區間上界為 +1.90 個百分點，接近預設界線。',
  '正值回歸的主指標用所有真實正值，不篩掉 p < 0.5 的樣本。正值回歸結果支持在這些切分和界線下的實質等效。',
  '端到端 MAE 的兩個配對區間都跨零。其他欄位可能仍含代理資訊，這是既有資料上的探索性消融。來源為 issue #15 獨立驗證輸出與結果報告。',
];
