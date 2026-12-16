import type { Page, SlideMeta } from '@open-slide/core';
import React from 'react';

export const meta: SlideMeta = { title: 'Matbench 實驗能隙：hurdle 模型（#10、#12）', createdAt: '2026-12-06T16:36:24.495Z' };

/* === FONTS + STYLES (injected once, keyed to this slide id) === */
const FONT_HREF = 'https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;700&family=Noto+Sans+TC:wght@400;700&display=swap';
const CSS = `
.i12{box-sizing:border-box;width:1920px;height:1080px;background:#f4f1e8;color:#18373b;font-family:'Noto Sans TC',sans-serif;padding:64px 108px 54px;display:flex;flex-direction:column;position:relative;overflow:hidden}
.i12:after{content:'';position:absolute;right:-100px;top:120px;width:540px;height:540px;border:1px solid #c3d1c8;border-radius:50%;box-shadow:0 0 0 70px #f4f1e8,0 0 0 71px #d8ded5,0 0 0 140px #f4f1e8,0 0 0 141px #e0e3da;z-index:0;opacity:.55}
.i12 .top,.i12 .bottom{position:relative;z-index:1;display:flex;justify-content:space-between;font:700 26px 'Barlow Condensed',sans-serif;letter-spacing:.14em}
.i12 .top{border-bottom:2px solid #18373b;padding-bottom:22px}
.i12 .top span{font:700 22px 'Noto Sans TC',sans-serif;letter-spacing:.05em}
.i12 .bottom{border-top:1px solid #9fb2a9;padding-top:20px;color:#587370}
.i12 .body{position:relative;z-index:1;flex:1;padding-top:64px}
.i12 .eyebrow{text-transform:none;color:#bd5a3b;font-weight:700;letter-spacing:.16em;font-size:27px;margin-bottom:26px}
.i12 h1{font-size:88px;line-height:1.3;margin:0;font-weight:700}
.i12 h2{font-size:62px;line-height:1.3;margin:0 0 48px;font-weight:700}
.i12 em{font-style:normal;color:#b44d31}
.i12 p{font-size:31px;line-height:1.6;margin:0}
.i12 .lead{font-size:36px;margin-top:44px}
.i12 .rule{width:270px;height:7px;background:#b44d31;margin:52px 0 40px}
.i12 small{font-size:23px;line-height:1.5;display:block;margin-top:40px;max-width:1600px;color:#536b6b}
.i12 .cols,.i12 .numbers{display:flex;gap:50px}
.i12 .cols section{flex:1;border-top:5px solid #18373b;padding-top:26px}
.i12 .cols section.accent{border-color:#b44d31}
.i12 .cols strong{font-size:36px;display:block;margin-bottom:14px}
.i12 .numbers>div{flex:1;border-top:5px solid #b44d31;padding-top:22px}
.i12 .numbers>div.muted{border-color:#18373b}
.i12 .numbers b{display:block;font:700 96px 'Barlow Condensed',sans-serif;line-height:1.1}
.i12 .numbers span{font-size:28px;line-height:1.45;display:block}
/* hurdle diagram */
.i12 .flow{display:flex;align-items:center;gap:26px;margin:20px 0 10px}
.i12 .flow .box{background:#18373b;color:#f4f1e8;padding:28px 32px;font-size:28px;line-height:1.5}
.i12 .flow .box b{font:700 40px 'Barlow Condensed',sans-serif;display:block}
.i12 .flow .stack{display:flex;flex-direction:column;gap:22px}
.i12 .flow .box.rust{background:#b44d31}
.i12 .flow i{font-style:normal;font-size:56px;color:#b44d31}
/* bars */
.i12 .barrow{display:flex;align-items:center;gap:28px;margin:17px 0;font-size:29px}
.i12 .barrow .lab{width:400px}
.i12 .bartrack{width:900px;height:34px;background:#dde4d9;position:relative}
.i12 .bartrack div{height:100%;background:#18373b}
.i12 .barrow.hl .bartrack div{background:#b44d31}
.i12 .barrow.ghost .bartrack div{background:#9fb2a9}
.i12 .barrow .val{font:700 38px 'Barlow Condensed',sans-serif;width:110px}
.i12 .barrow .ci{font-size:23px;color:#536b6b}
/* forest plot */
.i12 .forest{position:relative;width:1700px}
.i12 .frow{display:flex;align-items:center;height:118px;border-bottom:1px solid #c9d4cb}
.i12 .frow .lab{width:330px;font-size:30px;font-weight:700}
.i12 .frow .lab span{display:block;font-size:22px;font-weight:400;color:#536b6b}
.i12 .plot{position:relative;width:1150px;height:100%}
.i12 .zero{position:absolute;top:0;bottom:0;width:2px;background:#18373b;opacity:.55}
.i12 .cil{position:absolute;height:3px}
.i12 .cil:before,.i12 .cil:after{content:'';position:absolute;top:-7px;width:2px;height:17px;background:inherit}
.i12 .cil:before{left:0}.i12 .cil:after{right:0}
.i12 .dot{position:absolute;width:14px;height:14px;border-radius:50%;margin:-6px 0 0 -7px}
.i12 .dia{position:absolute;width:20px;height:20px;margin:-9px 0 0 -10px;transform:rotate(45deg);background:#18373b}
.i12 .frow .verdict{width:220px;font-size:27px;padding-left:24px}
.i12 .axis{display:flex;margin-left:330px;width:1150px;position:relative;height:40px;font:500 24px 'Barlow Condensed',sans-serif;color:#536b6b}
.i12 .axis span{position:absolute;transform:translateX(-50%);top:10px}
.i12 .legend{display:flex;gap:34px;font-size:24px;margin-top:18px;margin-left:330px;color:#334}
.i12 .legend i{display:inline-block;width:14px;height:14px;border-radius:50%;margin-right:10px;vertical-align:middle}
/* tables */
.i12 table{border-collapse:collapse;width:1600px;font-size:29px}
.i12 th,.i12 td{padding:14px 20px;border-bottom:1px solid #a7b9ad;text-align:left}
.i12 th{font-weight:700;background:#dfe9df}
.i12 td:first-child{font-weight:700}
.i12 tr.hl td{color:#b44d31}
.i12 td.num,.i12 th.num{text-align:right;font-family:'Barlow Condensed',sans-serif;font-size:34px}
.i12 th.num{font-family:'Noto Sans TC',sans-serif;font-size:27px}
.i12 .checks{display:grid;grid-template-columns:1fr 1fr;gap:28px 56px}
.i12 .checks div{border-left:6px solid #18373b;padding:6px 0 6px 26px}
.i12 .checks div.accent{border-color:#b44d31}
.i12 .checks b{display:block;font-size:31px;margin-bottom:6px}
.i12 .checks span{font-size:26px;line-height:1.5;color:#334f52}
/* leaderboard dot chart */
.i12 .lbrow{display:flex;align-items:center;height:30px;font-size:22px}
.i12 .lbrow .lab{width:400px;text-align:right;padding-right:26px}
.i12 .lbrow.ours{color:#b44d31;font-weight:700}
.i12 .lbrow .plot{position:relative;width:1000px;height:100%;border-left:1px solid #a7b9ad}
.i12 .lbrow .val{width:110px;padding-left:22px;font:700 28px 'Barlow Condensed',sans-serif}
.i12 .lbrow .vd{font-size:21px;color:#536b6b}
.i12 .lbaxis{position:relative;margin-left:400px;width:1000px;height:34px;font:500 23px 'Barlow Condensed',sans-serif;color:#536b6b}
.i12 .lbaxis span{position:absolute;transform:translateX(-50%);top:6px}
.i12 table.tight{font-size:24px}
.i12 table.tight th,.i12 table.tight td{padding:7px 16px}
.i12 table.tight td.num{font-size:28px}
.i12 .backup{color:#587370}
.i12 table.xt{font-size:22px}
.i12 table.xt th,.i12 table.xt td{padding:0 14px}
.i12 table.xt td.num{font-size:25px}
.i12 small.near{margin-top:14px}
@media (prefers-reduced-motion:no-preference){.i12 .body{animation:i12rise .45s ease both}@keyframes i12rise{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:none}}}
`;
if (typeof document !== 'undefined') {
  let link = document.getElementById('osd-webfont-issue12') as HTMLLinkElement | null;
  if (!link) { link = document.createElement('link'); link.id = 'osd-webfont-issue12'; link.rel = 'stylesheet'; document.head.appendChild(link); }
  if (link.href !== FONT_HREF) link.href = FONT_HREF;
  let style = document.getElementById('osd-styles-issue12');
  if (!style) { style = document.createElement('style'); style.id = 'osd-styles-issue12'; document.head.appendChild(style); }
  if (style.textContent !== CSS) style.textContent = CSS;
}

/* === FRAME === */
const Frame = ({ n, children }: { n: string; children: React.ReactNode }) => (
  <main className="i12">
    <div className="top">PHYS 5910 <span>實驗能隙預測 · Issue #10 ＋ #12</span></div>
    <div className="body">{children}</div>
    <div className="bottom">MATBENCH · EXPT_GAP <span>{n}</span></div>
  </main>
);

/* === FOREST PLOT (paired ΔMAE, eV) === */
const SPLIT_COLORS = ['#1f5fa8', '#d07a1f', '#3a8a3a'];
const LO = -0.1, HI = 0.03, W = 1150;
const x = (v: number) => ((v - LO) / (HI - LO)) * W;
type Est = [number, number, number]; // mean, lo, hi
type Row = { name: string; role: string; splits: Est[]; pooled: Est; verdict: string };
const Forest = ({ rows }: { rows: Row[] }) => (
  <div className="forest">
    {rows.map(r => (
      <div className="frow" key={r.name}>
        <div className="lab">{r.name}<span>{r.role}</span></div>
        <div className="plot">
          <div className="zero" style={{ left: x(0) }} />
          {[...r.splits, r.pooled].map(([m, lo, hi], i) => {
            const top = 24 + i * 22, pooled = i === 3, c = pooled ? '#18373b' : SPLIT_COLORS[i];
            return (
              <React.Fragment key={i}>
                <div className="cil" style={{ left: x(lo), width: x(hi) - x(lo), top, background: c, height: pooled ? 4 : 3 }} />
                <div className={pooled ? 'dia' : 'dot'} style={{ left: x(m), top, background: c }} />
              </React.Fragment>
            );
          })}
        </div>
        <div className="verdict">{r.verdict}</div>
      </div>
    ))}
    <div className="axis">{[-0.1, -0.08, -0.06, -0.04, -0.02, 0, 0.02].map(t => <span key={t} style={{ left: x(t) }}>{t === 0 ? '0' : t.toFixed(2)}</span>)}</div>
    <div className="legend">{['split 5913', 'split 5914', 'split 5915'].map((s, i) => <span key={s}><i style={{ background: SPLIT_COLORS[i] }} />{s}</span>)}<span><i style={{ background: '#18373b', borderRadius: 0, transform: 'rotate(45deg)' }} />合併</span></div>
  </div>
);

/* === LEADERBOARD (official folds, paired with B; leaderboard-compare/leaderboard_compare.json) === */
type Lb = [string, number, number, number, string, boolean]; // name, mae, lo, hi, verdict vs B, ours
const LB: Lb[] = [
  ['XStack', 0.2773, 0.258, 0.297, '榜單較好', false],
  ['Darwin', 0.28655, 0.267, 0.307, '榜單較好', false],
  ['Ax/SAASBO CrabNet v1.2.7', 0.331, 0.309, 0.354, '榜單較好', false],
  ['MODNet v0.1.12', 0.3327, 0.311, 0.355, '榜單較好', false],
  ['CrabNet', 0.3463, 0.323, 0.371, '平手', false],
  ['MODNet v0.1.10', 0.347, 0.326, 0.368, '平手', false],
  ['Ax+CrabNet v1.2.1', 0.3566, 0.333, 0.381, '平手', false],
  ['B：hurdle HGB（#10）', 0.3566, 0.332, 0.383, '', true],
  ['Ax(10/90)+CrabNet v1.2.7', 0.3632, 0.339, 0.388, '平手', false],
  ['AlchemBERT', 0.3746, 0.351, 0.399, '平手', false],
  ['CrabNet v1.2.1', 0.3757, 0.352, 0.4, '平手', false],
  ['AMMExpress v2020', 0.4161, 0.391, 0.443, 'B 較好', false],
  ['A：直接 HGB（#10）', 0.4283, 0.407, 0.451, 'B 較好', true],
  ['RF-SCM/Magpie', 0.4461, 0.424, 0.469, 'B 較好', false],
  ['gptchem', 0.4544, 0.426, 0.485, 'B 較好', false],
];
const L0 = 0.25, L1 = 0.49, LW = 1000;
const lx = (v: number) => ((v - L0) / (L1 - L0)) * LW;
const LbChart = () => (
  <div>
    {LB.map(([n, m, lo, hi, vd, ours]) => {
      const c = ours ? '#b44d31' : '#18373b';
      return (
        <div className={`lbrow ${ours ? 'ours' : ''}`} key={n}>
          <div className="lab">{n}</div>
          <div className="plot">
            <div className="cil" style={{ left: lx(lo), width: lx(hi) - lx(lo), top: 14, background: c }} />
            <div className="dot" style={{ left: lx(m), top: 15, background: c }} />
          </div>
          <div className="val">{m.toFixed(3)}</div>
          <div className="vd">{vd}</div>
        </div>
      );
    })}
    <div className="lbaxis">{[0.25, 0.3, 0.35, 0.4, 0.45].map(t => <span key={t} style={{ left: lx(t) }}>{t.toFixed(2)}</span>)}</div>
  </div>
);

/* === PAGES === */
const Title: Page = () => (
  <Frame n="01">
    <div className="eyebrow">期末專題 · 實驗能隙 Experiment 1 ＋ 2</div>
    <h1>先判斷有沒有能隙，<br /><em>能讓能隙預測更準嗎？</em></h1>
    <p className="lead">#10 hurdle vs 直接回歸 · #12 新切分穩健性、門檻優化與 TabPFN 基準</p>
    <div className="rule" />
    <p>元素集合互斥外測 · 與 Matbench 排行榜配對比較 · CPU 與 GPU 重跑位元相同</p>
  </Frame>
);

const Problem: Page = () => (
  <Frame n="02">
    <div className="eyebrow">物理問題與起點論文</div>
    <h2>一半的材料能隙恰好是 0</h2>
    <div className="cols">
      <section><strong>為什麼難</strong><p>4,604 筆實驗能隙中 2,450 筆（53%）是金屬，能隙恰為 0。直接回歸會把金屬預測成小正值，也把絕緣體往平均拉。</p></section>
      <section className="accent"><strong>起點：Zhuo 等 2018</strong><p>先用 SVC 分類金屬／非金屬，再只用非金屬訓練 SVR 預測能隙。本組把這個兩段式（hurdle）放進嚴格的未見元素集合外測。</p></section>
    </div>
    <small>Y. Zhuo, A. Mansouri Tehrani, J. Brgoch, “Predicting the Band Gaps of Inorganic Solids by Machine Learning,” J. Phys. Chem. Lett. 9, 1668 (2018). DOI 10.1021/acs.jpclett.8b00124。資料集即 Matbench 的 matbench_expt_gap。</small>
  </Frame>
);

const Claims: Page = () => (
  <Frame n="03">
    <div className="eyebrow">本組要展示的主張</div>
    <h2>四個可驗證的主張</h2>
    <div className="checks">
      <div className="accent"><b>① hurdle 比直接回歸好（#10）</b><span>同特徵、同 HGB 家族、同候選數，在元素集合互斥的外測上 B 的 MAE 低於 A。</span></div>
      <div className="accent"><b>② 換三組新切分仍成立（#12）</b><span>B − A 在每組新切分的 95% 區間都 &lt; 0。</span></div>
      <div><b>③ 但贏不了強基準（#12）</b><span>對 TabPFN 直接回歸 T 平手；把 hurdle 的兩段換成 TabPFN（TB）才最好。</span></div>
      <div><b>④ 在排行榜上的位置（#10）</b><span>官方五折上 B 與第 5–11 名平手，前四名明確較好。</span></div>
    </div>
  </Frame>
);

const DataCard: Page = () => (
  <Frame n="04">
    <div className="eyebrow">資料卡</div>
    <h2>只用化學組成預測實驗能隙</h2>
    <table className="tight">
      <tbody>
        {[['來源', 'Matbench v0.1 matbench_expt_gap（Dunn 等 2020）；原始資料 Zhuo 等 2018'],
          ['授權', 'Matbench 程式 MIT；資料集本身的授權條款未在 Matbench 文件標示（待查）'],
          ['筆數', '4,604 筆；2,450 筆能隙為 0（53%）；3,705 組不同元素集合'],
          ['一筆樣本', '一個化學式＋一個實驗能隙，例：CaF2 → 9.92 eV；輸入轉成 Magpie 132 欄'],
          ['切分', '官方五折（KFold, seed 18012019）；元素集合互斥五折：#10 用 seed 5910，#12 用 5913／5914／5915'],
          ['保留測試', '每個外折只開一次；選模只看外折內再分的 3 個內折'],
        ].map(r => <tr key={r[0]}><td>{r[0]}</td><td>{r[1]}</td></tr>)}
      </tbody>
    </table>
    <small>只有組成、沒有晶體結構：同組成不同晶相無法區分，部分標籤疑似錯誤（issue #8）。</small>
  </Frame>
);

const Baselines: Page = () => (
  <Frame n="05">
    <div className="eyebrow">基準與預算</div>
    <h2>每個方法都用相同的候選數與選模規則</h2>
    <table className="tight">
      <thead><tr><th>方法</th><th>候選</th><th>角色</th></tr></thead>
      <tbody>
        {[['Dummy', '訓練折中位數／平均', '最低基準'],
          ['RF 500 棵、CatBoost', '#10 各 2／4 組，內折調參', '常用強基準'],
          ['A：直接 HGB', 'H01–H04（4 組）', '直接回歸'],
          ['T：直接 TabPFN（V3_5 權重）', 'T01–T04（4／8／16／32 估計器）', '強基準（#12）'],
          ['B：hurdle HGB', 'H01–H04 × {G1, G2@0.5}', '本組方法'],
          ['TB：hurdle TabPFN', 'T01–T04 × {G1, G2@0.5}', '延伸（#12）'],
        ].map(r => <tr key={r[0]} className={r[0].startsWith('B') || r[0].startsWith('TB') ? 'hl' : ''}>{r.map((c, i) => <td key={i}>{c}</td>)}</tr>)}
      </tbody>
    </table>
    <small>HGB 不早停（固定迭代數，候選含 150／250 輪）。選模一律用內三折 MAE；排行榜只作外部參考，不是等預算比較。</small>
  </Frame>
);

const Method: Page = () => (
  <Frame n="06">
    <div className="eyebrow">方法 · hurdle 模型（自繪，依 Zhuo 等 2018 的兩段式）</div>
    <h2>先判斷有沒有能隙，再預測多大</h2>
    <div className="flow">
      <div className="box">化學式<b>Magpie 132</b></div>
      <i>→</i>
      <div className="stack">
        <div className="box">分類器 p<br /><b>P(gap &gt; 0)</b></div>
        <div className="box">回歸器 r<br /><b>gap | gap &gt; 0</b></div>
      </div>
      <i>→</i>
      <div className="box rust">組合規則<br /><b>G2@0.5：p ≥ 0.5 ? r : 0</b></div>
      <i>→</i>
      <div className="box">能隙<b>eV</b></div>
    </div>
    <small>本組修改：SVC／SVR 換成 Magpie＋HGB（或 TabPFN），兩元件共用一列超參數，組合規則由內折選。B′：同一組 p、r，另在 8 種門檻中選。G1 = p·r。</small>
  </Frame>
);

const PaperRepro: Page = () => (
  <Frame n="07">
    <div className="eyebrow">論文重現</div>
    <h2>回歸重現；分類低 2.4 個百分點</h2>
    <table>
      <thead><tr><th>項目</th><th className="num">原文</th><th className="num">本組</th><th>差異原因</th></tr></thead>
      <tbody>
        {[['分類 accuracy（作者切分）', '0.92', '0.896', '作者 2022 公開切分是否等同論文未確認'],
          ['正值回歸 RMSE（eV）', '0.45', '0.441', '在誤差內'],
          ['正值回歸 R²', '0.90', '0.901', '在誤差內'],
          ['Zhuo 方法移到官方五折 MAE', '—', '0.397', '論文未報 Matbench；四捨五入至 0.01 eV、單一 seed'],
        ].map(r => <tr key={r[0]}>{r.map((c, i) => <td key={i} className={i === 1 || i === 2 ? 'num' : ''}>{c}</td>)}</tr>)}
      </tbody>
    </table>
    <small>原文數字取自 Zhuo 等 2018 補充表 S2；重跑作者公開設定（reports/round2-zhuo.md）。</small>
  </Frame>
);

const Main10: Page = () => (
  <Frame n="08">
    <div className="eyebrow">#10 主表 · 外測 MAE（eV）· 3 seeds × 5 折</div>
    <h2>hurdle B 在兩種切分都比 A 低約 0.07 eV</h2>
    <table className="tight">
      <thead><tr><th>層</th><th>方法</th><th className="num">內驗證</th><th className="num">grouped 外測</th><th className="num">官方五折外測</th></tr></thead>
      <tbody>
        {[['基準', 'Dummy 中位數', '—', '0.976', '0.976'],
          ['基準', 'RF（全選 R01）', '0.494', '0.466 ± 0.008', '0.446 ± 0.020'],
          ['基準', 'CatBoost（全選 C04）', '0.475', '0.455 ± 0.004', '0.445 ± 0.028'],
          ['基準', 'A：直接 HGB', '0.465', '0.441 ± 0.003', '0.428 ± 0.028'],
          ['論文延伸', 'B：hurdle HGB', '0.387', '0.364 ± 0.017', '0.357 ± 0.036'],
          ['差值', 'B − A', '−0.078', '−0.077 [−0.093, −0.060]', '−0.072 [−0.087, −0.057]'],
        ].map(r => <tr key={r[1]} className={r[1].startsWith('B') ? 'hl' : ''}>{r.map((c, i) => <td key={i} className={i >= 2 ? 'num' : ''}>{c}</td>)}</tr>)}
      </tbody>
    </table>
    <small>± 為 fold SD（ddof=1）；HGB 不抽樣，三個 seed 結果相同（seed SD 0）。[ ] 為元素集合 bootstrap 95% 區間。內驗證為 grouped 內三折。</small>
  </Frame>
);

const Leaderboard: Page = () => (
  <Frame n="09">
    <div className="eyebrow">Matbench 排行榜 · 官方五折 MAE（eV）· 同一批 4,604 筆逐筆配對</div>
    <h2>B 約第 8 名，與第 5–11 名平手</h2>
    <LbChart />
    <small className="near">線段為元素集合 bootstrap 95% 區間；右欄為 B − 該項配對區間的判定。榜單 14 項取自 repo 的 benchmarks/（2026-11-21 核對）。不是等預算比較；官方五折在設計 B 前已看過。</small>
  </Frame>
);

const Design: Page = () => (
  <Frame n="10">
    <div className="eyebrow">#12 實驗設計 · 先封存再開外測</div>
    <h2>三組新切分 × 5 外折 = 15 個單元</h2>
    <div className="numbers">
      <div className="muted"><b>3 × 5 × 3</b><span>切分 × 外折 × 內折<br />元素集合互斥、依 gap &gt; 0 分層</span></div>
      <div className="muted"><b>1,080</b><span>內折 fit：CPU 540、T 180、TB 360<br />只用來選模</span></div>
      <div><b>124</b><span>外折 fit：CPU 79、T 15、TB 30<br />選擇封存後各開一次</span></div>
    </div>
    <small>protocol 在任何真實標籤 fit 前凍結（SHA256 48ea249c…）。選擇寫成唯讀檔，外測要核對其 SHA 才會開跑。CPU：myLinux 4 核；GPU：Colab T4。</small>
  </Frame>
);

const MAE: Page = () => {
  const rows: [string, number, string, string][] = [
    ['A：直接 HGB', 0.440, '[0.419, 0.460]', ''],
    ['T：直接 TabPFN（＝S）', 0.371, '[0.351, 0.390]', ''],
    ['B：hurdle HGB', 0.370, '[0.347, 0.393]', ''],
    ["B′：hurdle HGB＋門檻", 0.361, '[0.338, 0.384]', ''],
    ['TB：hurdle TabPFN', 0.319, '[0.297, 0.341]', 'hl'],
    ['oracle 分類（診斷）', 0.206, '[0.194, 0.219]', 'ghost'],
  ];
  return (
    <Frame n="11">
      <div className="eyebrow">#12 外測 MAE（eV）· 三切分平均</div>
      <h2>TabPFN hurdle 最低；B 與 T 幾乎相同</h2>
      {rows.map(([lab, v, ci, cls]) => (
        <div className={`barrow ${cls}`} key={lab}>
          <span className="lab">{lab}</span>
          <div className="bartrack"><div style={{ width: (v / 0.5) * 900 }} /></div>
          <span className="val">{v.toFixed(3)}</span>
          <span className="ci">{ci}</span>
        </div>
      ))}
      <small>橫條起點為 0、終點 0.5 eV。[ ] 為合併元素集合 bootstrap 95% 區間。Dummy 中位數 0.976。15 個單元的 S 全選 T，所以 S 與 T 相同。</small>
    </Frame>
  );
};

const Deltas: Page = () => (
  <Frame n="12">
    <div className="eyebrow">#12 預先登記的配對差 · ΔMAE（eV），&lt; 0 代表前者較好</div>
    <Forest rows={[
      { name: 'B − S', role: '主要比較', splits: [[-0.005, -0.0211, 0.0114], [-0.0038, -0.0202, 0.0123], [0.0052, -0.0109, 0.0214]], pooled: [-0.0012, -0.0145, 0.0121], verdict: '平手' },
      { name: 'B − A', role: '穩健性', splits: [[-0.0748, -0.0924, -0.057], [-0.0713, -0.088, -0.0546], [-0.0641, -0.0802, -0.0482]], pooled: [-0.07, -0.0839, -0.0562], verdict: '穩定：B 較好' },
      { name: 'B′ − B', role: '門檻優化', splits: [[-0.0114, -0.0241, 0.0011], [-0.0015, -0.0101, 0.007], [-0.0127, -0.0259, 0.0003]], pooled: [-0.0085, -0.0156, -0.0014], verdict: '只在合併後' },
      { name: 'TB − T', role: '延伸', splits: [[-0.0485, -0.0617, -0.0359], [-0.0509, -0.0637, -0.0386], [-0.0547, -0.0678, -0.0419]], pooled: [-0.0514, -0.0626, -0.0408], verdict: 'TB 較好' },
      { name: 'TB − B', role: '延伸', splits: [[-0.0436, -0.0606, -0.0273], [-0.047, -0.0646, -0.0296], [-0.06, -0.0786, -0.042]], pooled: [-0.0502, -0.0639, -0.0369], verdict: 'TB 較好' },
    ]} />
  </Frame>
);

const Reading: Page = () => (
  <Frame n="13">
    <div className="eyebrow">判讀</div>
    <h2>hurdle 的優勢只在同一個 HGB 家族內</h2>
    <div className="cols">
      <section><strong>成立</strong><p>B − A 在三組切分都落在 −0.064 至 −0.075 eV，與 #10 的 −0.077 同量級。</p></section>
      <section className="accent"><strong>不成立</strong><p>B − S 平手（−0.001 eV）。TabPFN 直接回歸已追上 hurdle HGB，不能說 hurdle 結構勝過強模型。</p></section>
      <section><strong>延伸</strong><p>把 p、r 都換成 TabPFN 的 TB 比 T、B 都低約 0.05 eV，三切分方向一致。</p></section>
    </div>
    <small>B′ 依 protocol 採用（合併區間上界 −0.0014 &lt; 0），但每個切分各自都是平手，效果小。</small>
  </Frame>
);

const Errors: Page = () => (
  <Frame n="14">
    <div className="eyebrow">誤差從哪裡來 · 三切分平均（eV）</div>
    <h2>hurdle 的收益幾乎都來自真零材料</h2>
    <table>
      <thead><tr><th>方法</th><th className="num">真零 MAE</th><th className="num">正值 MAE</th><th className="num">零的貢獻</th><th className="num">正的貢獻</th><th className="num">RMSE</th></tr></thead>
      <tbody>
        {[['A', '0.319', '0.577', '0.170', '0.270', '0.804'], ['T', '0.254', '0.504', '0.135', '0.236', '0.734'], ['B', '0.202', '0.559', '0.108', '0.262', '0.895'], ['B′', '0.159', '0.591', '0.085', '0.276', '0.878'], ['TB', '0.160', '0.500', '0.085', '0.234', '0.811']].map(r => (
          <tr key={r[0]} className={r[0] === 'TB' ? 'hl' : ''}>{r.map((c, i) => <td key={i} className={i ? 'num' : ''}>{c}</td>)}</tr>
        ))}
      </tbody>
    </table>
    <small>B 比 A 的零貢獻少 0.062，正貢獻只少 0.008；代價是 RMSE 變大，近零正值被歸零。TB 同時保有零的收益與 TabPFN 在正值的精度。</small>
  </Frame>
);

const Ablation: Page = () => (
  <Frame n="15">
    <div className="eyebrow">消融 · 相對 B，每次只改一項</div>
    <h2>收益來自分類器與硬門檻</h2>
    <table>
      <thead><tr><th>改動</th><th className="num">ΔMAE（eV）</th><th>合併 95% 區間</th><th>判定</th></tr></thead>
      <tbody>
        {[['換規則（G1 ↔ G2@0.5）', '+0.023', '[+0.015, +0.031]', 'B 較好'], ['回歸器用全部列（含零）', '+0.001', '[−0.008, +0.011]', '平手'], ['拿掉分類器（p = 1）', '+0.691', '[+0.646, +0.738]', 'B 較好'], ['oracle 分類器', '−0.163', '[−0.184, −0.144]', 'oracle 較好']].map(r => (
          <tr key={r[0]} className={r[0].startsWith('oracle') ? 'hl' : ''}>{r.map((c, i) => <td key={i} className={i === 1 ? 'num' : ''}>{c}</td>)}</tr>
        ))}
      </tbody>
    </table>
    <small>#12 三切分合併；#10 grouped 方向一致（換規則 +0.038、無分類器 +0.686、oracle −0.163）。oracle 把 B 從 0.370 降到 0.206 eV：剩下的誤差大部分是分類錯誤。</small>
  </Frame>
);

const Repro: Page = () => (
  <Frame n="16">
    <div className="eyebrow">可重現性</div>
    <h2>數字不只跑一次</h2>
    <div className="checks">
      <div><b>獨立 verifier</b><span>不匯入執行程式；重算 15 個選擇、外測 ID、13 個方法的指標、配對差與 bootstrap 區間，全部一致。</span></div>
      <div><b>#10 乾淨環境重跑</b><span>新 venv、同一輸入：1,791 個 fit 的預測 SHA256 全部相同，fold_metrics 位元相同。</span></div>
      <div className="accent"><b>CPU 乾淨重跑：619 / 619 相同</b><span>myLinux 新目錄、新 venv、同一份封存選擇；預測 SHA256 全部相同，summary 位元相同。</span></div>
      <div className="accent"><b>GPU 重現：65 / 65 相同</b><span>新的 Colab T4 runtime 重跑 split 5913 的 T（內 60＋外 5）；選擇相同，預測差 0（容差 1e−3 eV）。</span></div>
    </div>
  </Frame>
);

const Limits: Page = () => (
  <Frame n="17">
    <div className="eyebrow">限制 · 什麼會推翻主張</div>
    <h2>這個結果能說到哪裡？</h2>
    <div className="cols">
      <section><strong>不是獨立外部測試</strong><p>所有切分都重用同一批 4,604 筆。B′ 與 TabPFN 是看過 #10 外測後才加入的；官方五折在設計 B 前已看過。</p></section>
      <section><strong>代價與範圍</strong><p>B 的 RMSE 比 A 大、近零正值變差。區間只重抽元素集合；TabPFN 預訓練不計入預算。</p></section>
      <section className="accent"><strong>會推翻的結果</strong><p>2018 年後新化合物上 B − A 區間含 0；或 TB 在官方五折不比 T 好。前者用外部資料測，後者見下一步。</p></section>
    </div>
    <small>TB、T 沒有官方五折成績，所以沒有榜單名次。GPU 只重現 split 5913 的 T。</small>
  </Frame>
);

const Next: Page = () => (
  <Frame n="18">
    <div className="eyebrow">下一步實驗</div>
    <h2>TB 在官方五折上能進前四名嗎？</h2>
    <div className="numbers">
      <div className="muted"><b>5 × 3</b><span>官方五折 × 內三折<br />候選同 #12：T01–T04 × {'{'}G1, G2@0.5{'}'}</span></div>
      <div className="muted"><b>≈ 2 h</b><span>Colab T4：內 180 fits、外 15 fits<br />先凍結 protocol，外測只開一次</span></div>
      <div><b>&lt; 0.333</b><span>TB − MODNet v0.1.12 配對區間<br />整段 &lt; 0 才算進前四</span></div>
    </div>
    <small>同時得到 T 的官方成績，可在榜單上分開 hurdle 結構與強回歸器的貢獻。官方五折已看過，結果只能當參考名次。</small>
  </Frame>
);

const End: Page = () => (
  <Frame n="19">
    <div className="eyebrow">結論</div>
    <h2>hurdle 對 HGB 穩定有效，<br /><em>但真正的勝出者是 TabPFN hurdle</em></h2>
    <div className="numbers">
      <div className="muted"><b>−0.07</b><span>B − A（eV）<br />#10 與 #12 四個切分皆 B 較好</span></div>
      <div className="muted"><b>−0.001</b><span>B − S（eV，#12 主要）<br />平手</span></div>
      <div><b>0.319</b><span>TB 外測 MAE（eV，grouped）<br />比 T、B 低約 0.05</span></div>
      <div className="muted"><b>第 8</b><span>B 在官方五折的榜單位置<br />與第 5–11 名平手</span></div>
    </div>
    <small>報告：reports/issue10_results.md、issue12_results.md · 證據：runs/myLinux-real-20261205、robustness-summary、leaderboard-compare</small>
  </Frame>
);

const BkLeaderboard: Page = () => (
  <Frame n="備用 A">
    <div className="eyebrow backup">備用 · TB 官方五折參考第 3（eV）</div>
    <table className="tight">
      <thead><tr><th>方法</th><th className="num">MAE</th><th className="num">fold SD</th><th className="num">TB − 該項</th><th>95% 配對區間</th><th>判定</th></tr></thead>
      <tbody>
        {[["XStack", "0.2773", "0.0147", "+0.0315", "[+0.0152, +0.0480]", "該項較好"],
          ["Darwin", "0.2865", "0.0093", "+0.0222", "[+0.0011, +0.0438]", "該項較好"],
          ["TB：TabPFN hurdle", "0.3087", "0.0302", "—", "—", "—"],
          ["Ax/SAASBO CrabNet", "0.3310", "0.0080", "−0.0222", "[−0.0410, −0.0037]", "TB 較好"],
          ["MODNet v0.1.12", "0.3327", "0.0267", "−0.0239", "[−0.0417, −0.0059]", "TB 較好"],
          ["T：TabPFN 直接回歸", "0.3521", "0.0266", "−0.0434", "[−0.0549, −0.0321]", "TB 較好"],
          ["B：HGB hurdle", "0.3566", "0.0364", "−0.0479", "[−0.0631, −0.0329]", "TB 較好"]].map(r => <tr key={r[0]} className={r[0].startsWith('TB') ? 'hl' : ''}>{r.map((c, i) => <td key={i} className={i >= 1 && i <= 3 ? 'num' : ''}>{c}</td>)}</tr>)}
      </tbody>
    </table>
    <small className="near">TB 通過 MODNet 前四門檻。官方折已用於 #10，名次僅作參考。</small>
  </Frame>
);

const BkSetup: Page = () => (
  <Frame n="備用 B">
    <div className="eyebrow backup">備用 · 切分、種子、超參數與選擇</div>
    <div className="checks">
      <div><b>切分</b><span>官方：KFold(5, shuffle, 18012019)。grouped：元素集合互斥、依 gap &gt; 0 分層；#10 seed 5910，#12 seed 5913／5914／5915。每外折再分 3 個內折。</span></div>
      <div><b>種子</b><span>#10 模型種子 5910／5911／5912（HGB 三者相同）；#12 每切分一個種子。bootstrap 10,000 次，種子 20261205。</span></div>
      <div><b>HGB H01–H04</b><span>max_iter 150／250 × learning_rate 0.08／0.04 × max_leaf_nodes 15／31；min_samples_leaf 20。</span></div>
      <div><b>TabPFN T01–T04</b><span>tabpfn 10.2.0、V3_5 權重；n_estimators 4／8／16／32。B′ 門檻：G2@0.3–0.7、G1、G3@0.1／0.2。</span></div>
      <div className="accent"><b>選擇（#10，30 單元）</b><span>B 全選 G2@0.5；A 全勝其他直接回歸。</span></div>
      <div className="accent"><b>選擇（#12，15 單元）</b><span>S 全選 T；T：T04 9、T01 3、T02 3；TB 全選 G2@0.5。</span></div>
    </div>
  </Frame>
);

const BkFailures: Page = () => (
  <Frame n="備用 C">
    <div className="eyebrow backup">備用 · 失敗案例（#10 grouped）與已修正的問題</div>
    <table className="tight">
      <thead><tr><th>化學式</th><th className="num">真值</th><th className="num">p</th><th className="num">r</th><th className="num">B</th><th>原因</th></tr></thead>
      <tbody>
        {[['CaF2', '9.92', '0.12', '9.34', '0', '回歸幾乎對，分類判為零，整筆歸零'], ['LaF3', '6.60', '0.45', '5.83', '0', 'p 略低於 0.5 的硬切代價'],
          ['MnF2', '9.90', '0.02', '3.42', '0', '含過渡金屬的氟化物被當成金屬'], ['Na2SO4 等', '0（標籤）', '0.87–0.93', '5.9–6.0', '5.9–6.0', '常見絕緣體標為 0，疑似標籤錯（#8）'],
        ].map(r => <tr key={r[0]}>{r.map((c, i) => <td key={i} className={i >= 1 && i <= 4 ? 'num' : ''}>{c}</td>)}</tr>)}
      </tbody>
    </table>
    <small>已修正：TB 內折 tb0 因 Colab 斷線重派 1 次（帳本記錄、未超上限）；verifier 會拒絕被竄改的預測或選擇；#10 protocol 經 v1→v3 修訂後才凍結開跑。</small>
  </Frame>
);

const BkAI: Page = () => (
  <Frame n="備用 D">
    <div className="eyebrow backup">備用 · AI 工具使用（依 NeurIPS checklist）</div>
    <div className="checks">
      <div><b>Claude（Claude Code）</b><span>實驗程式、執行、獨立 verifier、摘要、報告與投影片。</span></div>
      <div><b>Codex（OpenAI）</b><span>#10 protocol v1–v3 起草、改善階段實作；#12 protocol 審查。</span></div>
      <div className="accent"><b>使用者</b><span>核准 protocol、決定主機與核數、操作 Colab 授權與部分執行、決定跑 TB。</span></div>
      <div className="accent"><b>如何確認</b><span>所有數字由程式產生，並由不匯入執行程式的 verifier 重算；CPU／GPU 重跑位元相同。</span></div>
    </div>
  </Frame>
);

export default [Title, Problem, Claims, DataCard, Baselines, Method, PaperRepro, Main10, Leaderboard, Design, MAE, Deltas, Reading, Errors, Ablation, Repro, Limits, Next, End,
  BkLeaderboard, BkSetup, BkFailures, BkAI] satisfies Page[];

/* === SPEAKER NOTES === */
export const notes: (string | undefined)[] = [
  '問題：實驗能隙裡一半是 0。先判斷有沒有能隙、再預測大小，能不能比直接回歸更準？#10 回答這個，#12 檢查它穩不穩、贏不贏得了強模型。',
  '物理上金屬的能隙恰為 0，資料中佔 53%。起點是 Zhuo 等 2018 的 SVC＋SVR 兩段式。',
  '四個主張，前兩個成立，第三個是我們發現的限制，第四個是外部參考。',
  '資料卡：4,604 筆、只有化學式。兩種切分：官方隨機五折，以及元素集合互斥的五折，後者更接近預測新化學系統。',
  '所有方法候選數相同、都用內三折選模；排行榜不是等預算比較。',
  'hurdle 把問題拆兩段：先分類有沒有能隙，再只用正值樣本回歸大小。硬門檻 G2@0.5 是內驗證選的。',
  '論文重現：回歸數字吻合，分類低 2.4 個百分點，原因未確認。',
  '#10 主表：B 在 grouped 與官方五折都比 A 低約 0.07 eV，區間不含 0。seed SD 為 0 因為 HGB 沒有隨機性。',
  '榜單：在同一批官方折逐筆配對，B 約第 8 名，與第 5 到 11 名平手，前四名明確較好。官方折我們之前看過，只當參考。',
  '#12：三組新切分，所有選模在內折完成並封存，外測各開一次。',
  'TB 0.319 最低；B 0.370 與 T 0.371 幾乎一樣；oracle 0.206 是分類完全正確時的下限。注意這些是 grouped 成績，不能和榜單比。',
  '黑色菱形是合併，三色是各切分。B − S 跨過 0，平手；B − A、TB − T、TB − B 三切分都在 0 左邊；B′ − B 只有合併後才離開 0。',
  '結論分三層：B 對 A 成立；B 對強基準不成立；TB 是延伸中最好的。',
  'hurdle 主要把真零材料預測對了；代價是近零正值被歸零，RMSE 變大。',
  '拿掉分類器誤差暴增；oracle 還能再降 0.16，所以瓶頸是分類。#10 與 #12 方向一致。',
  '#10 重跑 1,791 份、#12 CPU 619 份、GPU 65 份預測，雜湊都相同；verifier 不共用執行程式。',
  '這是穩健性分析，不是獨立外部測試。會推翻主張的是外部新資料上 B − A 消失，或 TB 在官方折不比 T 好。',
  '下一步：TB 與 T 在官方五折跑一次，約 2 小時 GPU，配對區間整段低於 MODNet v0.1.12 才算進前四。',
  '一句話：hurdle 對 HGB 穩定有效，但要拿最好成績，應該用 TabPFN 做 hurdle 的兩段。',
  "#14 在相同的 4,604 筆官方測試列比較 14 個公開條目及 B、T、TB。TB 依平均 MAE 排第 3，對 MODNet v0.1.12 的配對區間為 −0.0417 至 −0.0059 eV，達到事前前四門檻。官方折已用於 #10。資料見 runs/issue14-official/leaderboard_compare.json。", '備用：切分、種子、超參數與選擇。', '備用：失敗案例與已修正的問題。', '備用：AI 工具使用。',
];
