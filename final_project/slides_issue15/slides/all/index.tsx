import type { Page, SlideMeta } from '@open-slide/core';
import React from 'react';
import Metal from '../../../slides_issue3/slides/issue3/index';
import Gap, { notes as gapNotes } from '../../../slides_issue12/slides/issue12/index';
import Valence, { Frame, notes as valenceNotes } from '../issue15/index';
import latest from './official_leaderboards_20261209.json';

export const meta: SlideMeta = { title: 'Matbench｜PHYS 5910 完整簡報' };
const newNames = new Set(['TabPFN-HYD-Universal-FT', 'RudraNet', 'Composition hurdle CatBoost']);
const gap = latest.gap[0].slice(1);
const metal = latest.metal.map(table => table.slice(1));
const official = [['TB', 0.3087], ['T', 0.3521], ['B', 0.3566]] as const;
const tbRank = 1 + gap.filter(row => Number(row[1]) < official[0][1]).length;
const countWithOurs = gap.length + official.length;
const site = 'https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_';

const Cover: Page = () => <Frame title="期末專題｜完整簡報" n="總覽">
  <p className="subject">PHYS 5910</p>
  <h1>用材料組成預測<br />金屬性與實驗能隙</h1>
  <div className="rule" />
  <p className="intro">金屬性泛化與錯分分析 → 能隙 hurdle 與官方五折 → 價電子特徵消融</p>
</Frame>;

const MetalBoard: Page = () => <Frame title="Matbench · 金屬性榜單" n="官網">
  <p className="subject">MATBENCH · EXPT_IS_METAL</p>
  <h2>官網分列機率 ROC AUC 與只有 BA 的條目</h2>
  <div className="leader-columns">
    {metal.map((rows, index) => <table className="leader-compact" key={index}>
      <thead><tr><th>{index === 0 ? '有機率 ROC AUC' : '僅列 BA'}</th><th>BA</th><th>ROC AUC</th></tr></thead>
      <tbody>{rows.map(row => <tr key={row[0]}><td>{row[0]}</td><td>{row[1]}</td><td>{row[3]}</td></tr>)}</tbody>
    </table>)}
  </div>
  <p className="caption">XStack 的機率 ROC AUC 為 0.9850。Darwin 的 BA 為 0.9598，官網未列其機率 AUC。</p>
  <p className="caption">兩區採不同排序指標。本組 #3 TabPFN 的官方五折 BA 為 0.9242。官網查核：{latest.asOf}。</p>
</Frame>;

const GapBoard: Page = () => <Frame title="Matbench · 實驗能隙榜單" n="官網">
  <p className="subject">MATBENCH · EXPT_GAP</p>
  <h2>官網 17 項，較 #14 封存比較新增 3 項</h2>
  <div className="leader-columns">
    {[gap.slice(0, 9), gap.slice(9)].map((rows, block) => <table className="leader-compact" key={block}>
      <thead><tr><th>名次</th><th>官網方法</th><th>MAE（eV）</th></tr></thead>
      <tbody>{rows.map((row, index) => <tr key={row[0]} className={newNames.has(row[0]) ? 'new-entry' : ''}>
        <td>{block * 9 + index + 1}</td><td>{row[0]}</td><td>{row[1]}</td>
      </tr>)}</tbody>
    </table>)}
  </div>
  <p className="caption">紅字為 #14 比較後出現在官網的條目。官網查核：{latest.asOf}。</p>
</Frame>;

const GapConclusion: Page = () => <Frame title="實驗能隙 · Issue #10 ＋ #12" n="分組結論">
  <p className="subject">元素集合互斥切分</p>
  <h2>TabPFN hurdle 在 #12 的分組切分誤差最低</h2>
  <table><thead><tr><th>方法</th><th>分組 MAE（eV）</th></tr></thead><tbody>
    <tr><td>TB · TabPFN hurdle</td><td>0.319</td></tr>
    <tr><td>B · HGB hurdle</td><td>0.370</td></tr>
    <tr><td>T · TabPFN 直接回歸</td><td>0.371</td></tr>
  </tbody></table>
  <p className="caption">三組分組切分均沿用 #12 封存。下一頁的官網參考名次以 #14 的官方五折 MAE 計算。</p>
</Frame>;

const Official: Page = () => <Frame title="實驗能隙 · Issue #14" n="官方五折">
  <p className="subject">MATBENCH 官方五折</p>
  <h2>TB 以 0.3087 eV 參考排第 {tbRank}／{countWithOurs}</h2>
  <table><thead><tr><th>方法</th><th>五折 MAE（eV）</th><th>五折 SD（eV）</th></tr></thead><tbody>
    <tr><td>TB · TabPFN hurdle</td><td>0.3087</td><td>0.0302</td></tr>
    <tr><td>T · TabPFN 直接回歸</td><td>0.3521</td><td>0.0266</td></tr>
    <tr><td>B · HGB hurdle</td><td>0.3566</td><td>0.0364</td></tr>
  </tbody></table>
  <p className="caption">官網 {gap.length} 項加入本組 TB、T、B 後按 MAE 排序。TB 低於新增的 TabPFN-HYD-Universal-FT（0.3171 eV）。</p>
  <p className="caption">#14 封存的 TB − MODNet 配對區間為 [−0.0417, −0.0059] eV。新增條目用官網點估計比較。</p>
</Frame>;

export default [Cover, ...Metal, MetalBoard, ...Gap.slice(0, 2), ...Gap.slice(3, 8), GapBoard,
  ...Gap.slice(9, 16), GapConclusion, Official, ...Valence, ...Gap.slice(20)] satisfies Page[];
export const notes = [
  '此版整合 #3–5 金屬性、#10／#12 能隙實驗、#14 官方五折及 #15 價電子消融。',
  ...Metal.map(() => undefined),
  `官網金屬性表按可用指標分兩區。機率 ROC AUC 由未二值化的正類機率驗算，僅有硬標籤的條目仍保留 BA。來源：${site}expt_is_metal/（${latest.asOf}）。`,
  ...gapNotes.slice(0, 2),
  ...gapNotes.slice(3, 8),
  `官網實驗能隙榜依 5 折平均 MAE 升序，17 筆公開提交。三筆新增是相對 #14 當時封存的 14 筆。來源：${site}expt_gap/（${latest.asOf}）。`,
  ...gapNotes.slice(9, 16),
  'Issue #12 的分組結果用於元素集合外推，保留三組切分的歷史 MAE。',
  `Issue #14 固定官方外五折、內三折。將三個本組方法的點估計插入 ${latest.asOf} 官網榜後，TB 參考第 ${tbRank}／${countWithOurs}，不代表官方提交。原實驗的配對區間只涵蓋當時保存的逐筆預測。來源：${site}expt_gap/；https://github.com/Lanli0226/matbench/commit/4ffc2760e61ab76d8f00b955bf241a9cbcd568b0`,
  ...valenceNotes,
  ...gapNotes.slice(20),
];
