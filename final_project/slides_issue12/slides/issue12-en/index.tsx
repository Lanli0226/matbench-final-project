import type { Page, SlideMeta } from '@open-slide/core';
import React from 'react';

export const meta: SlideMeta = { title: 'Matbench experimental band gap: hurdle models (#10, #12)', createdAt: '2026-12-06T16:36:24.495Z' };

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
  let link = document.getElementById('osd-webfont-issue12-en') as HTMLLinkElement | null;
  if (!link) { link = document.createElement('link'); link.id = 'osd-webfont-issue12-en'; link.rel = 'stylesheet'; document.head.appendChild(link); }
  if (link.href !== FONT_HREF) link.href = FONT_HREF;
  let style = document.getElementById('osd-styles-issue12-en');
  if (!style) { style = document.createElement('style'); style.id = 'osd-styles-issue12-en'; document.head.appendChild(style); }
  if (style.textContent !== CSS) style.textContent = CSS;
}

/* === FRAME === */
const Frame = ({ n, children }: { n: string; children: React.ReactNode }) => (
  <main className="i12">
    <div className="top">PHYS 5910 <span>Experimental band gap · Issues #10 + #12</span></div>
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
    <div className="legend">{['split 5913', 'split 5914', 'split 5915'].map((s, i) => <span key={s}><i style={{ background: SPLIT_COLORS[i] }} />{s}</span>)}<span><i style={{ background: '#18373b', borderRadius: 0, transform: 'rotate(45deg)' }} />pooled</span></div>
  </div>
);

/* === LEADERBOARD (official folds, paired with B; leaderboard-compare/leaderboard_compare.json) === */
type Lb = [string, number, number, number, string, boolean]; // name, mae, lo, hi, verdict vs B, ours
const LB: Lb[] = [
  ['XStack', 0.2773, 0.258, 0.297, 'entry better', false],
  ['Darwin', 0.28655, 0.267, 0.307, 'entry better', false],
  ['Ax/SAASBO CrabNet v1.2.7', 0.331, 0.309, 0.354, 'entry better', false],
  ['MODNet v0.1.12', 0.3327, 0.311, 0.355, 'entry better', false],
  ['CrabNet', 0.3463, 0.323, 0.371, 'tie', false],
  ['MODNet v0.1.10', 0.347, 0.326, 0.368, 'tie', false],
  ['Ax+CrabNet v1.2.1', 0.3566, 0.333, 0.381, 'tie', false],
  ['B: hurdle HGB (#10)', 0.3566, 0.332, 0.383, '', true],
  ['Ax(10/90)+CrabNet v1.2.7', 0.3632, 0.339, 0.388, 'tie', false],
  ['AlchemBERT', 0.3746, 0.351, 0.399, 'tie', false],
  ['CrabNet v1.2.1', 0.3757, 0.352, 0.4, 'tie', false],
  ['AMMExpress v2020', 0.4161, 0.391, 0.443, 'B better', false],
  ['A: direct HGB (#10)', 0.4283, 0.407, 0.451, 'B better', true],
  ['RF-SCM/Magpie', 0.4461, 0.424, 0.469, 'B better', false],
  ['gptchem', 0.4544, 0.426, 0.485, 'B better', false],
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
    <div className="eyebrow">Final project · Experimental band gap, Experiments 1 + 2</div>
    <h1>Predict "gap or no gap" first:<br /><em>does it improve band-gap MAE?</em></h1>
    <p className="lead">#10 hurdle vs direct regression · #12 robustness on new splits, threshold tuning and a TabPFN baseline</p>
    <div className="rule" />
    <p>Element-set-disjoint outer tests · paired comparison with the Matbench leaderboard · CPU and GPU reruns bit-identical</p>
  </Frame>
);

const Problem: Page = () => (
  <Frame n="02">
    <div className="eyebrow">Physics problem and starting paper</div>
    <h2>Half of the materials have a band gap of exactly 0</h2>
    <div className="cols">
      <section><strong>Why it is hard</strong><p>2,450 of 4,604 experimental gaps (53%) are metals with gap exactly 0. Direct regression predicts small positive gaps for metals and pulls insulators toward the mean.</p></section>
      <section className="accent"><strong>Start: Zhuo et al. 2018</strong><p>An SVC first separates metals from non-metals; an SVR trained only on non-metals then predicts the gap. We test this two-stage (hurdle) idea on strict unseen-element-set outer tests.</p></section>
    </div>
    <small>Y. Zhuo, A. Mansouri Tehrani, J. Brgoch, "Predicting the Band Gaps of Inorganic Solids by Machine Learning," J. Phys. Chem. Lett. 9, 1668 (2018). DOI 10.1021/acs.jpclett.8b00124. The dataset is Matbench matbench_expt_gap.</small>
  </Frame>
);

const Claims: Page = () => (
  <Frame n="03">
    <div className="eyebrow">What we will show</div>
    <h2>Four testable claims</h2>
    <div className="checks">
      <div className="accent"><b>① Hurdle beats direct regression (#10)</b><span>Same features, same HGB family, same number of candidates: on element-set-disjoint outer tests B has lower MAE than A.</span></div>
      <div className="accent"><b>② It holds on three new splits (#12)</b><span>The 95% interval of B − A is below 0 on every new split.</span></div>
      <div><b>③ But it does not beat a strong baseline (#12)</b><span>B ties direct TabPFN regression T; replacing both hurdle stages with TabPFN (TB) is best.</span></div>
      <div><b>④ Leaderboard position (#10)</b><span>On the official folds B ties entries ranked 5–11; the top four are clearly better.</span></div>
    </div>
  </Frame>
);

const DataCard: Page = () => (
  <Frame n="04">
    <div className="eyebrow">Data card</div>
    <h2>Predicting experimental band gaps from composition only</h2>
    <table className="tight">
      <tbody>
        {[['Source', 'Matbench v0.1 matbench_expt_gap (Dunn et al. 2020); original data Zhuo et al. 2018'],
          ['License', 'Matbench code: MIT; the dataset license itself is not stated in the Matbench docs (to be checked)'],
          ['Size', '4,604 rows; 2,450 with gap 0 (53%); 3,705 distinct element sets'],
          ['One sample', 'One formula + one measured gap, e.g. CaF2 → 9.92 eV; featurized as 132 Magpie columns'],
          ['Splits', 'Official 5 folds (KFold, seed 18012019); element-set-disjoint 5 folds: seed 5910 (#10), 5913/5914/5915 (#12)'],
          ['Held-out test', 'Each outer fold opened once; model selection uses only 3 inner folds inside the outer training set'],
        ].map(r => <tr key={r[0]}><td>{r[0]}</td><td>{r[1]}</td></tr>)}
      </tbody>
    </table>
    <small>Composition only, no crystal structure: polymorphs cannot be told apart, and some labels look wrong (issue #8).</small>
  </Frame>
);

const Baselines: Page = () => (
  <Frame n="05">
    <div className="eyebrow">Baselines and budget</div>
    <h2>Every method gets the same candidate count and selection rule</h2>
    <table className="tight">
      <thead><tr><th>Method</th><th>Candidates</th><th>Role</th></tr></thead>
      <tbody>
        {[['Dummy', 'training-fold median / mean', 'floor'],
          ['RF 500 trees, CatBoost', '#10: 2 / 4 configs, tuned on inner folds', 'common strong baselines'],
          ['A: direct HGB', 'H01–H04 (4 configs)', 'direct regression'],
          ['T: direct TabPFN (V3_5 weights)', 'T01–T04 (4/8/16/32 estimators)', 'strong baseline (#12)'],
          ['B: hurdle HGB', 'H01–H04 × {G1, G2@0.5}', 'our method'],
          ['TB: hurdle TabPFN', 'T01–T04 × {G1, G2@0.5}', 'extension (#12)'],
        ].map(r => <tr key={r[0]} className={r[0].startsWith('B') || r[0].startsWith('TB') ? 'hl' : ''}>{r.map((c, i) => <td key={i}>{c}</td>)}</tr>)}
      </tbody>
    </table>
    <small>HGB without early stopping (fixed iterations, 150 or 250). Selection always by inner 3-fold MAE. The leaderboard is an external reference, not an equal-budget comparison.</small>
  </Frame>
);

const Method: Page = () => (
  <Frame n="06">
    <div className="eyebrow">Method · hurdle model (own drawing, after the two-stage scheme of Zhuo et al. 2018)</div>
    <h2>First decide whether there is a gap, then how large</h2>
    <div className="flow">
      <div className="box">Formula<b>Magpie 132</b></div>
      <i>→</i>
      <div className="stack">
        <div className="box">Classifier p<br /><b>P(gap &gt; 0)</b></div>
        <div className="box">Regressor r<br /><b>gap | gap &gt; 0</b></div>
      </div>
      <i>→</i>
      <div className="box rust">Combine rule<br /><b>G2@0.5: p ≥ 0.5 ? r : 0</b></div>
      <i>→</i>
      <div className="box">Gap<b>eV</b></div>
    </div>
    <small>Our changes: SVC/SVR replaced by Magpie + HGB (or TabPFN); both parts share one hyperparameter row; the combine rule is chosen on inner folds. B′: same p and r, rule chosen from 8 thresholds. G1 = p·r.</small>
  </Frame>
);

const PaperRepro: Page = () => (
  <Frame n="07">
    <div className="eyebrow">Paper reproduction</div>
    <h2>Regression reproduced; classification 2.4 points lower</h2>
    <table>
      <thead><tr><th>Item</th><th className="num">Paper</th><th className="num">Ours</th><th>Reason for difference</th></tr></thead>
      <tbody>
        {[['Classification accuracy (author split)', '0.92', '0.896', 'unconfirmed whether the 2022 public split equals the paper split'],
          ['Positive-gap regression RMSE (eV)', '0.45', '0.441', 'within error'],
          ['Positive-gap regression R²', '0.90', '0.901', 'within error'],
          ['Zhuo method on official folds, MAE', '—', '0.397', 'not in paper; outputs rounded to 0.01 eV, one seed'],
        ].map(r => <tr key={r[0]}>{r.map((c, i) => <td key={i} className={i === 1 || i === 2 ? 'num' : ''}>{c}</td>)}</tr>)}
      </tbody>
    </table>
    <small>Paper values from Zhuo et al. 2018, Supplementary Table S2; rerun of the authors' public settings (reports/round2-zhuo.md).</small>
  </Frame>
);

const Main10: Page = () => (
  <Frame n="08">
    <div className="eyebrow">#10 main table · outer-test MAE (eV) · 3 seeds × 5 folds</div>
    <h2>Hurdle B is ~0.07 eV below A on both split types</h2>
    <table className="tight">
      <thead><tr><th>Tier</th><th>Method</th><th className="num">Inner val.</th><th className="num">Grouped test</th><th className="num">Official test</th></tr></thead>
      <tbody>
        {[['Baseline', 'Dummy median', '—', '0.976', '0.976'],
          ['Baseline', 'RF (all R01)', '0.494', '0.466 ± 0.008', '0.446 ± 0.020'],
          ['Baseline', 'CatBoost (all C04)', '0.475', '0.455 ± 0.004', '0.445 ± 0.028'],
          ['Baseline', 'A: direct HGB', '0.465', '0.441 ± 0.003', '0.428 ± 0.028'],
          ['Extension', 'B: hurdle HGB', '0.387', '0.364 ± 0.017', '0.357 ± 0.036'],
          ['Delta', 'B − A', '−0.078', '−0.077 [−0.093, −0.060]', '−0.072 [−0.087, −0.057]'],
        ].map(r => <tr key={r[1]} className={r[1].startsWith('B') ? 'hl' : ''}>{r.map((c, i) => <td key={i} className={i >= 2 ? 'num' : ''}>{c}</td>)}</tr>)}
      </tbody>
    </table>
    <small>± is fold SD (ddof = 1); HGB has no sampling, so all three seeds agree (seed SD 0). [ ] is the element-set bootstrap 95% CI. Inner validation is the grouped inner 3 folds.</small>
  </Frame>
);

const Leaderboard: Page = () => (
  <Frame n="09">
    <div className="eyebrow">Matbench leaderboard · official-fold MAE (eV) · paired row by row on the same 4,604 rows</div>
    <h2>B would rank ~8th and ties entries ranked 5–11</h2>
    <LbChart />
    <small className="near">Lines are element-set bootstrap 95% CIs; the right column is the verdict of the paired CI of B − entry. 14 entries from the repo's benchmarks/ (checked 2026-11-21). Not equal budget; we had seen official-fold results before designing B.</small>
  </Frame>
);

const Design: Page = () => (
  <Frame n="10">
    <div className="eyebrow">#12 design · seal selections, then open the outer test</div>
    <h2>3 new splits × 5 outer folds = 15 units</h2>
    <div className="numbers">
      <div className="muted"><b>3 × 5 × 3</b><span>splits × outer × inner folds<br />element-set-disjoint, stratified by gap &gt; 0</span></div>
      <div className="muted"><b>1,080</b><span>inner fits: CPU 540, T 180, TB 360<br />used only for selection</span></div>
      <div><b>124</b><span>outer fits: CPU 79, T 15, TB 30<br />each opened once after sealing</span></div>
    </div>
    <small>Protocol frozen before any real-label fit (SHA256 48ea249c…). Selections are written read-only; the outer run checks their SHA before starting. CPU: myLinux, 4 cores; GPU: Colab T4.</small>
  </Frame>
);

const MAE: Page = () => {
  const rows: [string, number, string, string][] = [
    ['A: direct HGB', 0.440, '[0.419, 0.460]', ''],
    ['T: direct TabPFN (= S)', 0.371, '[0.351, 0.390]', ''],
    ['B: hurdle HGB', 0.370, '[0.347, 0.393]', ''],
    ["B′: hurdle HGB + threshold", 0.361, '[0.338, 0.384]', ''],
    ['TB: hurdle TabPFN', 0.319, '[0.297, 0.341]', 'hl'],
    ['Oracle gate (diagnostic)', 0.206, '[0.194, 0.219]', 'ghost'],
  ];
  return (
    <Frame n="11">
      <div className="eyebrow">#12 outer-test MAE (eV) · mean of three splits</div>
      <h2>TabPFN hurdle is lowest; B and T are almost equal</h2>
      {rows.map(([lab, v, ci, cls]) => (
        <div className={`barrow ${cls}`} key={lab}>
          <span className="lab">{lab}</span>
          <div className="bartrack"><div style={{ width: (v / 0.5) * 900 }} /></div>
          <span className="val">{v.toFixed(3)}</span>
          <span className="ci">{ci}</span>
        </div>
      ))}
      <small>Bars span 0 to 0.5 eV. [ ] is the pooled element-set bootstrap 95% CI. Dummy median 0.976. S picked T in all 15 units, so S equals T.</small>
    </Frame>
  );
};

const Deltas: Page = () => (
  <Frame n="12">
    <div className="eyebrow">#12 pre-registered paired differences · ΔMAE (eV); &lt; 0 means the first method is better</div>
    <Forest rows={[
      { name: 'B − S', role: 'primary', splits: [[-0.005, -0.0211, 0.0114], [-0.0038, -0.0202, 0.0123], [0.0052, -0.0109, 0.0214]], pooled: [-0.0012, -0.0145, 0.0121], verdict: 'tie' },
      { name: 'B − A', role: 'robustness', splits: [[-0.0748, -0.0924, -0.057], [-0.0713, -0.088, -0.0546], [-0.0641, -0.0802, -0.0482]], pooled: [-0.07, -0.0839, -0.0562], verdict: 'stable: B better' },
      { name: 'B′ − B', role: 'threshold tuning', splits: [[-0.0114, -0.0241, 0.0011], [-0.0015, -0.0101, 0.007], [-0.0127, -0.0259, 0.0003]], pooled: [-0.0085, -0.0156, -0.0014], verdict: 'pooled only' },
      { name: 'TB − T', role: 'extension', splits: [[-0.0485, -0.0617, -0.0359], [-0.0509, -0.0637, -0.0386], [-0.0547, -0.0678, -0.0419]], pooled: [-0.0514, -0.0626, -0.0408], verdict: 'TB better' },
      { name: 'TB − B', role: 'extension', splits: [[-0.0436, -0.0606, -0.0273], [-0.047, -0.0646, -0.0296], [-0.06, -0.0786, -0.042]], pooled: [-0.0502, -0.0639, -0.0369], verdict: 'TB better' },
    ]} />
  </Frame>
);

const Reading: Page = () => (
  <Frame n="13">
    <div className="eyebrow">Interpretation</div>
    <h2>The hurdle advantage holds only within the HGB family</h2>
    <div className="cols">
      <section><strong>Holds</strong><p>B − A lies between −0.064 and −0.075 eV on all three splits, the same size as #10's −0.077.</p></section>
      <section className="accent"><strong>Does not hold</strong><p>B − S is a tie (−0.001 eV). Direct TabPFN already matches hurdle HGB, so the hurdle structure does not beat a strong model.</p></section>
      <section><strong>Extension</strong><p>TB, with TabPFN for both p and r, is ~0.05 eV below both T and B, in the same direction on all three splits.</p></section>
    </div>
    <small>B′ is adopted per protocol (pooled CI upper bound −0.0014 &lt; 0), but each split on its own is a tie; the effect is small.</small>
  </Frame>
);

const Errors: Page = () => (
  <Frame n="14">
    <div className="eyebrow">Where the error comes from · mean of three splits (eV)</div>
    <h2>The hurdle gain comes from true-zero materials</h2>
    <table>
      <thead><tr><th>Method</th><th className="num">MAE (0)</th><th className="num">MAE (&gt;0)</th><th className="num">0 share</th><th className="num">&gt;0 share</th><th className="num">RMSE</th></tr></thead>
      <tbody>
        {[['A', '0.319', '0.577', '0.170', '0.270', '0.804'], ['T', '0.254', '0.504', '0.135', '0.236', '0.734'], ['B', '0.202', '0.559', '0.108', '0.262', '0.895'], ['B′', '0.159', '0.591', '0.085', '0.276', '0.878'], ['TB', '0.160', '0.500', '0.085', '0.234', '0.811']].map(r => (
          <tr key={r[0]} className={r[0] === 'TB' ? 'hl' : ''}>{r.map((c, i) => <td key={i} className={i ? 'num' : ''}>{c}</td>)}</tr>
        ))}
      </tbody>
    </table>
    <small>Share = contribution to total MAE. B cuts A's zero share by 0.062, its positive share by only 0.008; near-zero positives get zeroed, so RMSE rises. TB keeps both gains.</small>
  </Frame>
);

const Ablation: Page = () => (
  <Frame n="15">
    <div className="eyebrow">Ablations · relative to B, one change at a time</div>
    <h2>The gain comes from the classifier and the hard gate</h2>
    <table>
      <thead><tr><th>Change</th><th className="num">ΔMAE (eV)</th><th>Pooled 95% CI</th><th>Verdict</th></tr></thead>
      <tbody>
        {[['Swap rule (G1 ↔ G2@0.5)', '+0.023', '[+0.015, +0.031]', 'B better'], ['Regressor on all rows (incl. zeros)', '+0.001', '[−0.008, +0.011]', 'tie'], ['No classifier (p = 1)', '+0.691', '[+0.646, +0.738]', 'B better'], ['Oracle classifier', '−0.163', '[−0.184, −0.144]', 'oracle better']].map(r => (
          <tr key={r[0]} className={r[0].startsWith('Oracle') ? 'hl' : ''}>{r.map((c, i) => <td key={i} className={i === 1 ? 'num' : ''}>{c}</td>)}</tr>
        ))}
      </tbody>
    </table>
    <small>#12, three splits pooled; #10 grouped agrees (swap +0.038, no classifier +0.686, oracle −0.163). The oracle takes B from 0.370 to 0.206 eV: most remaining error is misclassification.</small>
  </Frame>
);

const Repro: Page = () => (
  <Frame n="16">
    <div className="eyebrow">Reproducibility</div>
    <h2>Every number was run more than once</h2>
    <div className="checks">
      <div><b>Independent verifier</b><span>Imports no runner code; recomputes the 15 selections, outer IDs, metrics of 13 methods, paired deltas and bootstrap CIs — all match.</span></div>
      <div><b>#10 clean-environment rerun</b><span>Fresh venv, same inputs: prediction SHA256 of all 1,791 fits identical; fold_metrics bit-identical.</span></div>
      <div className="accent"><b>#12 CPU rerun: 619 / 619 identical</b><span>New directory and venv on myLinux, same sealed selection; all prediction SHA256 identical, summary bit-identical.</span></div>
      <div className="accent"><b>#12 GPU rerun: 65 / 65 identical</b><span>Fresh Colab T4 runtime reran T on split 5913 (60 inner + 5 outer); same selections, prediction difference 0 (tolerance 1e−3 eV).</span></div>
    </div>
  </Frame>
);

const Limits: Page = () => (
  <Frame n="17">
    <div className="eyebrow">Limitations · what would overturn the claims</div>
    <h2>How far do these results go?</h2>
    <div className="cols">
      <section><strong>Not an independent external test</strong><p>All splits reuse the same 4,604 rows. B′ and TabPFN were added after seeing #10's outer tests; official-fold results were seen before B was designed.</p></section>
      <section><strong>Costs and scope</strong><p>B has higher RMSE than A and worse near-zero positives. CIs resample element sets only; TabPFN pretraining is not counted in the budget.</p></section>
      <section className="accent"><strong>Would overturn</strong><p>B − A CI containing 0 on compounds reported after 2018, or TB not beating T on the official folds. Test the first with external data, the second next.</p></section>
    </div>
    <small>TB and T have no official-fold score, hence no leaderboard rank. The GPU rerun covers only T on split 5913.</small>
  </Frame>
);

const Next: Page = () => (
  <Frame n="18">
    <div className="eyebrow">Next experiment</div>
    <h2>Does TB reach the top four on the official folds?</h2>
    <div className="numbers">
      <div className="muted"><b>5 × 3</b><span>official folds × inner folds<br />candidates as #12: T01–T04 × {'{'}G1, G2@0.5{'}'}</span></div>
      <div className="muted"><b>≈ 2 h</b><span>Colab T4: 180 inner + 15 outer fits<br />freeze the protocol, open the test once</span></div>
      <div><b>&lt; 0.333</b><span>paired CI of TB − MODNet v0.1.12<br />entirely &lt; 0 to claim top four</span></div>
    </div>
    <small>This also gives T an official score, separating the hurdle structure from the strong regressor on the leaderboard. The official folds were already seen, so the rank is a reference only.</small>
  </Frame>
);

const End: Page = () => (
  <Frame n="19">
    <div className="eyebrow">Conclusion</div>
    <h2>The hurdle reliably helps HGB,<br /><em>but the real winner is the TabPFN hurdle</em></h2>
    <div className="numbers">
      <div className="muted"><b>−0.07</b><span>B − A (eV)<br />B better on all four grouped splits</span></div>
      <div className="muted"><b>−0.001</b><span>B − S (eV, #12 primary)<br />tie</span></div>
      <div><b>0.319</b><span>TB outer MAE (eV, grouped)<br />~0.05 below T and B</span></div>
      <div className="muted"><b>8th</b><span>B on the official folds<br />ties entries ranked 5–11</span></div>
    </div>
    <small>Reports: reports/issue10_results.md, issue12_results.md · Evidence: runs/myLinux-real-20261205, robustness-summary, leaderboard-compare</small>
  </Frame>
);

const BkLeaderboard: Page = () => (
  <Frame n="Backup A">
    <div className="eyebrow backup">Backup · TB ranks 3rd on the official folds (reference, eV)</div>
    <table className="tight">
      <thead><tr><th>Method</th><th className="num">MAE</th><th className="num">fold SD</th><th className="num">TB − entry</th><th>95% paired CI</th><th>Verdict</th></tr></thead>
      <tbody>
        {[["XStack", "0.2773", "0.0147", "+0.0315", "[+0.0152, +0.0480]", "entry better"],
          ["Darwin", "0.2865", "0.0093", "+0.0222", "[+0.0011, +0.0438]", "entry better"],
          ["TB: TabPFN hurdle", "0.3087", "0.0302", "—", "—", "—"],
          ["Ax/SAASBO CrabNet", "0.3310", "0.0080", "−0.0222", "[−0.0410, −0.0037]", "TB better"],
          ["MODNet v0.1.12", "0.3327", "0.0267", "−0.0239", "[−0.0417, −0.0059]", "TB better"],
          ["T: direct TabPFN", "0.3521", "0.0266", "−0.0434", "[−0.0549, −0.0321]", "TB better"],
          ["B: HGB hurdle", "0.3566", "0.0364", "−0.0479", "[−0.0631, −0.0329]", "TB better"]].map(r => <tr key={r[0]} className={r[0].startsWith('TB') ? 'hl' : ''}>{r.map((c, i) => <td key={i} className={i >= 1 && i <= 3 ? 'num' : ''}>{c}</td>)}</tr>)}
      </tbody>
    </table>
    <small className="near">TB beats the MODNet top-four threshold. The official folds were used in #10, so the ranking is a reference.</small>
  </Frame>
);

const BkSetup: Page = () => (
  <Frame n="Backup B">
    <div className="eyebrow backup">Backup · splits, seeds, hyperparameters and selection</div>
    <div className="checks">
      <div><b>Splits</b><span>Official: KFold(5, shuffle, 18012019). Grouped: element-set-disjoint, stratified by gap &gt; 0; #10 seed 5910, #12 seeds 5913/5914/5915. 3 inner folds per outer fold.</span></div>
      <div><b>Seeds</b><span>#10 model seeds 5910/5911/5912 (HGB identical across them); #12 one seed per split. Bootstrap 10,000 draws, seed 20261205.</span></div>
      <div><b>HGB H01–H04</b><span>max_iter 150/250 × learning_rate 0.08/0.04 × max_leaf_nodes 15/31; min_samples_leaf 20.</span></div>
      <div><b>TabPFN T01–T04</b><span>tabpfn 10.2.0, V3_5 weights; n_estimators 4/8/16/32. B′ rules: G2@0.3–0.7, G1, G3@0.1/0.2.</span></div>
      <div className="accent"><b>Selection (#10, 30 units)</b><span>B always picked G2@0.5; A beat the other direct regressors in every unit.</span></div>
      <div className="accent"><b>Selection (#12, 15 units)</b><span>S always picked T; T: T04 9, T01 3, T02 3; TB always G2@0.5.</span></div>
    </div>
  </Frame>
);

const BkFailures: Page = () => (
  <Frame n="Backup C">
    <div className="eyebrow backup">Backup · failure cases (#10 grouped) and issues fixed</div>
    <table className="tight">
      <thead><tr><th>Formula</th><th className="num">True</th><th className="num">p</th><th className="num">r</th><th className="num">B</th><th>Why</th></tr></thead>
      <tbody>
        {[['CaF2', '9.92', '0.12', '9.34', '0', 'regressor nearly right, classifier said zero'], ['LaF3', '6.60', '0.45', '5.83', '0', 'cost of the hard cut just below 0.5'],
          ['MnF2', '9.90', '0.02', '3.42', '0', 'transition-metal fluoride taken for a metal'], ['Na2SO4 etc.', '0 (label)', '0.87–0.93', '5.9–6.0', '5.9–6.0', 'common insulator labelled 0; likely label error (#8)'],
        ].map(r => <tr key={r[0]}>{r.map((c, i) => <td key={i} className={i >= 1 && i <= 4 ? 'num' : ''}>{c}</td>)}</tr>)}
      </tbody>
    </table>
    <small>Fixed: TB inner shard tb0 re-dispatched once after a Colab disconnect (logged, within the cap); the verifier rejects tampered predictions or selections; the #10 protocol went through v1→v3 before it was frozen.</small>
  </Frame>
);

const BkAI: Page = () => (
  <Frame n="Backup D">
    <div className="eyebrow backup">Backup · use of AI tools (NeurIPS checklist)</div>
    <div className="checks">
      <div><b>Claude (Claude Code)</b><span>Experiment code, runs, independent verifier, summaries, reports and slides.</span></div>
      <div><b>Codex (OpenAI)</b><span>Drafted #10 protocol v1–v3 and the improvement-stage code; reviewed the #12 protocol.</span></div>
      <div className="accent"><b>Team</b><span>Approved protocols, chose hosts and cores, handled Colab authorization and some runs, decided to run TB.</span></div>
      <div className="accent"><b>How we checked</b><span>All numbers come from code and are recomputed by a verifier that imports no runner code; CPU/GPU reruns are bit-identical.</span></div>
    </div>
  </Frame>
);

export default [Title, Problem, Claims, DataCard, Baselines, Method, PaperRepro, Main10, Leaderboard, Design, MAE, Deltas, Reading, Errors, Ablation, Repro, Limits, Next, End,
  BkLeaderboard, BkSetup, BkFailures, BkAI] satisfies Page[];

/* === SPEAKER NOTES === */
export const notes: (string | undefined)[] = [
  'Question: half of the experimental gaps are zero. Does predicting "gap or not" first, then the size, beat direct regression? #10 answers that; #12 checks whether it is robust and whether it beats a strong model.',
  'Metals have a gap of exactly zero, 53% of the data. Our starting point is the SVC + SVR two-stage model of Zhuo et al. 2018.',
  'Four claims: the first two hold, the third is a limit we found, the fourth is an external reference.',
  'Data card: 4,604 rows, formula only. Two split types: the official random five folds, and element-set-disjoint folds, which are closer to predicting new chemical systems.',
  'All methods get the same number of candidates and are selected on inner folds; the leaderboard is not an equal-budget comparison.',
  'The hurdle splits the task: classify whether there is a gap, then regress the size on positive rows only. The hard gate G2@0.5 was chosen on inner folds.',
  'Paper reproduction: the regression numbers match; classification is 2.4 points lower, reason unconfirmed.',
  '#10 main table: B is about 0.07 eV below A on both grouped and official folds, with intervals excluding zero. Seed SD is zero because HGB has no randomness.',
  'Leaderboard: paired row by row on the same official folds, B would rank about 8th, tied with ranks 5 to 11; the top four are clearly better. We had seen these folds before, so this is a reference.',
  '#12: three new splits; all selection was done on inner folds and sealed; each outer test was opened once.',
  'TB at 0.319 is lowest; B 0.370 and T 0.371 are almost equal; the oracle at 0.206 is the floor if classification were perfect. These are grouped scores and cannot be compared with the leaderboard.',
  'Black diamonds are pooled, colors are the splits. B − S crosses zero: a tie. B − A, TB − T and TB − B are left of zero on every split; B′ − B leaves zero only when pooled.',
  'Three levels: B beats A; B does not beat the strong baseline; TB is the best extension.',
  'The hurdle mostly gets true-zero materials right; the cost is that near-zero positives are zeroed and RMSE grows.',
  'Removing the classifier blows up the error; the oracle could still cut 0.16, so the bottleneck is classification. #10 and #12 agree.',
  '#10 reran 1,791 predictions, #12 CPU 619 and GPU 65, all with identical hashes; the verifier shares no code with the runner.',
  'This is a robustness analysis, not an independent external test. The claims fall if B − A vanishes on new external data, or TB is not better than T on the official folds.',
  'Next: run TB and T once on the official folds, about 2 GPU hours; TB enters the top four only if its paired interval against MODNet v0.1.12 is entirely below zero.',
  'In one sentence: the hurdle reliably helps HGB, but for the best score use TabPFN for both hurdle stages.',
  "Issue #14 compares 14 public entries and B, T and TB on the same 4,604 official test rows. TB is third by MAE and beats the MODNet v0.1.12 threshold (paired 95% CI −0.0417 to −0.0059 eV). The official folds were used in #10. See runs/issue14-official/leaderboard_compare.json.", 'Backup: splits, seeds, hyperparameters and selection.', 'Backup: failure cases and fixed issues.', 'Backup: AI tool use.',
];
