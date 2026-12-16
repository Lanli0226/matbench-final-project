// Builds the PHYS 5910 final-project deck (Traditional Chinese, ~12 min talk + backup slides).
// Every number comes from final_project/reports/*.md and final_project/runs/neural-results/*.json.
// Usage: NODE_PATH=<dir with pptxgenjs> node final_project/slides/build_deck.js <out.pptx> <apply_theme.js>
const path = require("path");
const pptxgen = require("pptxgenjs");

const OUT = process.argv[2] || "final_project/output/pptx/Matbench-期末報告.pptx";
const { applyTheme } = require(process.argv[3]);

const FONT = "Microsoft JhengHei";
const THEME = {
  name: "Band Gap",
  headFontFace: FONT,
  bodyFontFace: FONT,
  colors: {
    dk1: "1B2333", lt1: "FFFFFF", dk2: "24324F", lt2: "EEF2F7",
    accent1: "138A7E", // CGCNN (structure)
    accent2: "D98E2B", // Transformer (composition)
    accent3: "7C8699", // tree models / earlier rounds
    accent4: "C9CED8", // leaderboard references
    accent5: "B8483E", // errors / misclassification
    accent6: "4C6FA8",
    hlink: "138A7E", folHlink: "4C6FA8",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.theme = { headFontFace: FONT, bodyFontFace: FONT };
pres.title = "晶體結構能讓能隙預測好多少？";
const C = pres.SchemeColor;

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.9, w: 8.8, h: 1.4,
      fontSize: 32, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 2.5, w: 8.8, h: 1.0,
      fontSize: 16, color: "C9D6EA", valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.lt1 },
  margin: [0.5, 0.5, 0.45, 0.5],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.28, w: 9.0, h: 0.75,
      fontSize: 22, bold: true, color: C.text2, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "PHYS 5910 期末專題｜Matbench 能隙與金屬性", options: { x: 0.5, y: 5.25, w: 6, h: 0.25,
      fontSize: 9, color: C.accent3, margin: 0 } } },
  ],
  slideNumber: { x: 9.0, y: 5.25, w: 0.5, h: 0.25, fontSize: 9, color: HEX.accent3, align: "right" },
});
pres.defineSlideMaster({
  title: "BACKUP",
  background: { color: HEX.lt2 },
  margin: [0.5, 0.5, 0.45, 0.5],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.28, w: 9.0, h: 0.75,
      fontSize: 22, bold: true, color: C.text2, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "備用頁", options: { x: 0.5, y: 5.25, w: 3, h: 0.25, fontSize: 9, color: C.accent3, margin: 0 } } },
  ],
  slideNumber: { x: 9.0, y: 5.25, w: 0.5, h: 0.25, fontSize: 9, color: HEX.accent3, align: "right" },
});

// ---------- helpers ----------
const text = (slide, t, o) => slide.addText(t, { isTextBox: true, margin: 0, fontSize: 14, color: C.text1, valign: "top", ...o });
const card = (slide, x, y, w, h, fill = C.background2, name) =>
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: fill }, objectName: name });
const bullets = (items, o = {}) => items.map((t, i) => ({ text: t, options: { bullet: { indent: 14 }, breakLine: i < items.length - 1, paraSpaceAfter: 6, ...o } }));
const stat = (slide, x, y, w, big, label, color, name) => {
  text(slide, big, { x, y, w, h: 0.75, fontSize: 40, bold: true, color, fontFace: "Arial", objectName: name });
  text(slide, label, { x, y: y + 0.78, w, h: 0.6, fontSize: 12, color: C.text2 });
};
const AX = { catAxisLabelColor: HEX.dk2, valAxisLabelColor: HEX.accent3, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  dataLabelFontFace: "+mn-lt", catAxisLabelFontSize: 12, valAxisLabelFontSize: 10, dataLabelFontSize: 11, dataLabelColor: HEX.dk1,
  valGridLine: { color: "E3E7EE", size: 0.5 }, catGridLine: { style: "none" }, titleFontFace: "+mn-lt", titleFontSize: 12, titleColor: HEX.dk2 };

let n = 0;
const add = (master, section) => { n += 1; return pres.addSlide({ masterName: master, sectionTitle: section }); };

// =====================================================================
pres.addSection({ title: "開場" });
// 1. title
{
  const s = add("TITLE_DARK", "開場");
  s.addText("晶體結構能讓能隙預測好多少？", { placeholder: "title" });
  s.addText("Matbench 四個任務：從樹模型到 CGCNN 與化學組成 Transformer\nPHYS 5910 期末專題　2026 年 12 月", { placeholder: "body" });
  s.addNotes("開場 30 秒。我們想回答的問題：預測材料的能隙與是否為金屬時，只看化學式夠不夠？加上晶體結構能多好多少？我們用 Matbench 的四個官方任務，做了三輪實驗。");
}

// 2. question + claims
{
  const s = add("CONTENT", "開場");
  s.addText("只看化學式夠嗎？我們用三個可檢驗的主張回答", { placeholder: "title" });
  card(s, 0.5, 1.2, 4.2, 3.75, C.background2, "why card");
  text(s, "為什麼重要", { x: 0.75, y: 1.4, w: 3.8, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
  s.addText(bullets([
    "能隙決定材料是金屬、半導體還是絕緣體",
    "寬能隙（> 3 eV）材料用於功率元件與紫外光電",
    "DFT 一筆要數小時；機器學習可先篩選候選",
    "許多新材料只有化學式、還沒有晶體結構",
  ], { fontSize: 14, color: HEX.dk1 }), { x: 0.75, y: 1.9, w: 3.75, h: 2.9, isTextBox: true, margin: 0, valign: "top" });
  const claims = [
    ["1", "結構有用", "MP 能隙：讀晶體結構的 CGCNN 比只看化學組成的模型低約 0.1 eV", C.accent1],
    ["2", "關鍵是距離", "把原子間距離換成常數，CGCNN 的優勢幾乎全部消失", C.accent1],
    ["3", "實驗資料太少", "實驗任務從頭訓練的神經網路輸給樹模型；加入 MP 資料才追上", C.accent2],
  ];
  claims.forEach(([k, h, b, col], i) => {
    const y = 1.2 + i * 1.28;
    s.addShape(pres.shapes.OVAL, { x: 5.0, y: y + 0.08, w: 0.5, h: 0.5, fill: { color: col }, line: { color: col }, objectName: `claim ${k} dot` });
    text(s, k, { x: 5.0, y: y + 0.08, w: 0.5, h: 0.5, fontSize: 18, bold: true, color: C.background1, align: "center", valign: "middle", fontFace: "Arial" });
    text(s, h, { x: 5.7, y, w: 3.8, h: 0.38, fontSize: 16, bold: true, color: C.text2 });
    text(s, b, { x: 5.7, y: y + 0.4, w: 3.8, h: 0.75, fontSize: 13, color: C.text1 });
  });
  s.addNotes("左邊是物理動機。右邊是今天要用證據支持的三個主張，後面每一張投影片都會對應其中一個。");
}

// 3. data card
{
  const s = add("CONTENT", "開場");
  s.addText("資料：四個官方任務，同一套五折切分與保留測試集", { placeholder: "title" });
  const hdr = { bold: true, color: HEX.lt1, fill: { color: HEX.dk2 }, fontSize: 12, valign: "middle" };
  const row = (cells) => cells.map((c) => ({ text: c, options: { fontSize: 12, color: HEX.dk1, valign: "middle" } }));
  s.addTable([
    [{ text: "任務", options: hdr }, { text: "一筆樣本", options: hdr }, { text: "筆數", options: { ...hdr, align: "right" } }, { text: "標籤", options: hdr }, { text: "主指標", options: hdr }],
    row(["expt_gap", "一個化學式", "4,604", "實驗量測能隙（eV）", "MAE ↓"]),
    row(["expt_is_metal", "一個化學式", "4,921", "實驗上是否為金屬", "ROC-AUC ↑"]),
    row(["mp_gap", "一個晶體結構", "106,113", "DFT（PBE）計算能隙", "MAE ↓"]),
    row(["mp_is_metal", "同一批晶體結構", "106,113", "PBE 能隙是否為 0", "ROC-AUC ↑"]),
  ], { x: 0.5, y: 1.2, w: 9.0, colW: [1.6, 1.8, 1.1, 2.7, 1.8], rowH: 0.4, border: { type: "solid", pt: 0.5, color: "D5DAE3" },
    fill: { color: HEX.lt1 }, fontFace: FONT });
  card(s, 0.5, 3.45, 4.3, 1.6, C.background2, "split card");
  text(s, "切分與防洩漏", { x: 0.7, y: 3.58, w: 4, h: 0.35, fontSize: 15, bold: true, color: C.text2 });
  text(s, "官方五折；每折訓練資料再固定取 10% 當內驗證（種子 5910，分類依標籤分層）。選模只看內驗證，選定後才開測試集一次。", { x: 0.7, y: 3.95, w: 3.95, h: 1.0, fontSize: 12 });
  card(s, 5.0, 3.45, 4.5, 1.6, C.background2, "source card");
  text(s, "來源與授權", { x: 5.2, y: 3.58, w: 4.1, h: 0.35, fontSize: 15, bold: true, color: C.text2 });
  text(s, "Matbench v0.1（Dunn 等人，npj Comput. Mater. 2020）；MP 部分來自 Materials Project。實驗任務沒有晶體結構，所以只能用化學式。", { x: 5.2, y: 3.95, w: 4.15, h: 1.0, fontSize: 12 });
  s.addNotes("資料卡：四個任務、樣本代表什麼、筆數、標籤。兩個 MP 任務是同一批晶體，只是標籤不同。所有模型共用官方五折與同一份內驗證切分。");
}

// =====================================================================
pres.addSection({ title: "基準與文獻重現" });
// 4. round 1-2 screening
{
  const s = add("CONTENT", "基準與文獻重現");
  s.addText("寬能隙篩選：直接學「> 3 eV 機率」多找到 24 個", { placeholder: "title" });
  s.addChart(pres.charts.BAR, [{ name: "命中數", labels: ["預測能隙值後排序", "預測 > 3 eV 機率", "Zhuo 兩階段（重現）", "RF/Magpie（公開）", "XStack（公開）"],
    values: [299, 323, 301, 304, 351] }], {
    x: 0.4, y: 1.15, w: 5.6, h: 3.9, barDir: "bar", ...AX, chartColors: [HEX.accent3, HEX.accent1, HEX.accent3, HEX.accent4, HEX.accent4],
    invertedColors: [HEX.accent3], showValue: true, dataLabelPosition: "outEnd", valAxisMinVal: 0, valAxisMaxVal: 400, valAxisHidden: true,
    showLegend: false, showTitle: true, title: "464 個名額中真值 > 3 eV 的命中數（五折合計）", catAxisOrientation: "maxMin", barGapWidthPct: 60,
  });
  card(s, 6.3, 1.2, 3.2, 3.8, C.background2, "screening note");
  text(s, "問題設定", { x: 6.5, y: 1.35, w: 2.9, h: 0.35, fontSize: 15, bold: true, color: C.text2 });
  s.addText(bullets([
    "只能量測約 1/10 的候選（每折前 10%）",
    "兩者用同一份 Magpie 特徵與梯度提升樹",
    "換成元素集合互斥的切分，優勢縮小為 +13",
  ], { fontSize: 12, color: HEX.dk1 }), { x: 6.5, y: 1.8, w: 2.85, h: 2.0, isTextBox: true, margin: 0, valign: "top" });
  text(s, "第一、二輪；433 個真正的寬能隙材料", { x: 6.5, y: 4.35, w: 2.9, h: 0.5, fontSize: 10, color: C.accent3 });
  s.addNotes("這是第一、二輪的樹模型結果。同樣只能挑 464 個，把問題直接學成「是否大於 3 eV」比先預測能隙再排序多找到 24 個。換成更嚴格的元素集合互斥切分，優勢縮小到 13 個，仍然同方向。XStack 是排行榜上的強基準。");
}

// 5. Zhuo reproduction
{
  const s = add("CONTENT", "基準與文獻重現");
  s.addText("文獻重現：Zhuo 的回歸指標重現，分類低 2.4 個百分點", { placeholder: "title" });
  const hdr = { bold: true, color: HEX.lt1, fill: { color: HEX.dk2 }, fontSize: 13, valign: "middle" };
  const r = (a, b, c, d) => [a, b, c, d].map((t, i) => ({ text: t, options: { fontSize: 13, color: HEX.dk1, align: i ? "right" : "left", valign: "middle" } }));
  s.addTable([
    [{ text: "指標（作者公開切分）", options: hdr }, { text: "論文", options: { ...hdr, align: "right" } }, { text: "本組重現", options: { ...hdr, align: "right" } }, { text: "差異", options: { ...hdr, align: "right" } }],
    r("SVC 金屬／非金屬準確率", "0.92", "0.8963", "−0.024"),
    r("SVR 能隙 RMSE（eV）", "0.45", "0.4409", "−0.009"),
    r("SVR 能隙 R²", "0.90", "0.9013", "+0.001"),
  ], { x: 0.5, y: 1.2, w: 5.4, colW: [2.4, 0.9, 1.1, 1.0], rowH: 0.45, border: { type: "solid", pt: 0.5, color: "D5DAE3" }, fontFace: FONT });
  text(s, "Zhuo, Mansouri Tehrani & Brgoch, J. Phys. Chem. Lett. 9, 1668 (2018)，補充資料表 S2；作者 2022 年公開程式與資料", { x: 0.5, y: 3.15, w: 5.4, h: 0.5, fontSize: 10, color: C.accent3 });
  card(s, 6.2, 1.2, 3.3, 3.85, C.background2, "zhuo port");
  text(s, "移植到 Matbench 官方五折", { x: 6.4, y: 1.35, w: 3.0, h: 0.35, fontSize: 15, bold: true, color: C.text2 });
  stat(s, 6.4, 1.8, 2.9, "0.397", "端到端 MAE（eV）\n同一測試集的樹模型為 0.436", HEX.accent3, "zhuo mae");
  s.addText(bullets([
    "分類差距原因未知：作者後來公開的切分不一定等於論文切分",
    "論文的 0.45 eV 只算正能隙樣本；官方 MAE 同時包含分類誤判",
  ], { fontSize: 11, color: HEX.dk1 }), { x: 6.4, y: 3.3, w: 2.95, h: 1.65, isTextBox: true, margin: 0, valign: "top" });
  text(s, "差異原因", { x: 0.5, y: 3.75, w: 5.4, h: 0.3, fontSize: 13, bold: true, color: C.text2 });
  text(s, "按原始字串比對，回歸測試集有 192/390 筆化學式也出現在訓練集；論文的數字可能因此偏樂觀。", { x: 0.5, y: 4.1, w: 5.4, h: 0.8, fontSize: 12 });
  s.addNotes("講義要求並列原文數字、我們的重現數字與差異原因。回歸兩項幾乎一樣，分類低 2.4 個百分點，原因目前無法確定。移植到官方五折後，MAE 0.397 eV，是實驗能隙任務上我們前輪最好的成績。");
}

// =====================================================================
pres.addSection({ title: "方法" });
// 6. method diagram
{
  const s = add("CONTENT", "方法");
  s.addText("方法：兩個神經網路，差別只在「看不看晶體結構」", { placeholder: "title" });
  // CGCNN panel
  card(s, 0.5, 1.15, 4.35, 3.05, C.background2, "cgcnn panel");
  text(s, "CGCNN（讀晶體結構）", { x: 0.7, y: 1.28, w: 4, h: 0.35, fontSize: 15, bold: true, color: C.accent1 });
  const atoms = [[1.25, 2.35], [2.05, 1.95], [2.05, 2.85], [2.85, 2.4], [1.45, 3.3]];
  [[0, 1], [0, 2], [1, 3], [2, 3], [0, 4], [2, 4]].forEach(([a, b], i) => {
    const [x1, y1] = atoms[a], [x2, y2] = atoms[b];
    s.addShape(pres.shapes.LINE, { x: Math.min(x1, x2) + 0.15, y: Math.min(y1, y2) + 0.15, w: Math.abs(x2 - x1) || 0.001, h: Math.abs(y2 - y1) || 0.001,
      flipV: (x2 - x1) * (y2 - y1) < 0, line: { color: HEX.accent1, width: 1.5 }, objectName: `bond ${i}` });
  });
  atoms.forEach(([x, y], i) => s.addShape(pres.shapes.OVAL, { x, y, w: 0.3, h: 0.3, fill: { color: i % 2 ? HEX.accent1 : HEX.dk2 }, line: { color: HEX.lt1, width: 1 }, objectName: `atom ${i}` }));
  text(s, "邊 = 近鄰\n邊的特徵 = 距離", { x: 1.1, y: 3.65, w: 2.0, h: 0.5, fontSize: 11, color: C.text2 });
  s.addText(bullets(["8 Å 內最多 12 個近鄰", "距離用高斯函數展開", "3 層卷積，64 維", "全晶體平均後輸出"], { fontSize: 11, color: HEX.dk1 }),
    { x: 3.2, y: 1.85, w: 1.6, h: 1.9, isTextBox: true, margin: 0, valign: "top" });
  // Transformer panel
  card(s, 5.15, 1.15, 4.35, 3.05, C.background2, "transformer panel");
  text(s, "化學組成 Transformer", { x: 5.35, y: 1.28, w: 4, h: 0.35, fontSize: 15, bold: true, color: C.accent2 });
  [["Ga", "0.4"], ["N", "0.4"], ["Al", "0.2"]].forEach(([el, f], i) => {
    const x = 5.45 + i * 0.75;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.95, w: 0.6, h: 0.6, rectRadius: 0.06, fill: { color: HEX.accent2 }, line: { color: HEX.accent2 }, objectName: `token ${el}` });
    text(s, el, { x, y: 1.95, w: 0.6, h: 0.38, fontSize: 15, bold: true, color: C.background1, align: "center", valign: "middle", fontFace: "Arial" });
    text(s, f, { x, y: 2.3, w: 0.6, h: 0.22, fontSize: 9, color: C.background1, align: "center", fontFace: "Arial" });
  });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 5.45, y: 2.8, w: 2.1, h: 0.5, rectRadius: 0.06, fill: { color: HEX.lt1 }, line: { color: HEX.accent2, width: 1 }, objectName: "attention box" });
  text(s, "自注意力 ×2 層", { x: 5.45, y: 2.8, w: 2.1, h: 0.5, fontSize: 12, color: C.text2, align: "center", valign: "middle" });
  text(s, "每個元素一個 token；同一化學式 → 同一個預測", { x: 5.45, y: 3.5, w: 2.2, h: 0.6, fontSize: 11, color: C.text2 });
  s.addText(bullets(["元素向量＋原子分率", "64 維、4 個注意力頭", "無位置編碼（順序無關）", "參考 CrabNet 的小型版"], { fontSize: 11, color: HEX.dk1 }),
    { x: 7.8, y: 1.85, w: 1.6, h: 1.9, isTextBox: true, margin: 0, valign: "top" });
  // shared budget
  text(s, "相同預算：每折試 2 個學習率 × 最多 80 epoch（耐心 10），選定後再訓練 2 個種子 → 每組 3 個種子。自繪圖；架構參考 Xie & Grossman, PRL 120, 145301 (2018) 與 Wang 等人, npj Comput. Mater. 7, 77 (2021)。",
    { x: 0.5, y: 4.35, w: 9.0, h: 0.75, fontSize: 11, color: C.text2 });
  s.addNotes("左邊 CGCNN 把晶體看成圖，原子是節點，近鄰是邊，邊帶有距離資訊。右邊 Transformer 只看化學式，每個元素一個 token，所以同一化學式的不同晶型一定得到同一個預測。兩者用完全相同的訓練預算與選模規則。我們縮小了模型規模，也只試兩個學習率。");
}

// =====================================================================
pres.addSection({ title: "結果" });
// 7. mp_gap main
{
  const s = add("CONTENT", "結果");
  s.addText("主張 1：讀晶體結構的 CGCNN 比只看組成的模型低 0.10 eV", { placeholder: "title" });
  s.addChart(pres.charts.BAR, [{ name: "MAE", labels: ["本組樹模型（含近鄰特徵）", "本組 Transformer", "CGCNN v2019（排行榜）", "本組 CGCNN", "coGN（排行榜最佳）"],
    values: [0.4785, 0.3599, 0.2972, 0.2622, 0.1559] }], {
    x: 0.4, y: 1.15, w: 5.7, h: 3.9, barDir: "bar", ...AX, chartColors: [HEX.accent3, HEX.accent2, HEX.accent4, HEX.accent1, HEX.accent4],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", valAxisMinVal: 0, valAxisMaxVal: 0.55, valAxisHidden: true,
    showLegend: false, showTitle: true, title: "mp_gap 五折平均測試 MAE（eV），越低越好", catAxisOrientation: "maxMin", barGapWidthPct: 55,
  });
  card(s, 6.35, 1.2, 3.15, 3.8, C.background2, "mp gap stats");
  stat(s, 6.55, 1.3, 2.8, "15/15", "同折、同種子配對中 CGCNN 都較低\n差距 0.086–0.107 eV", HEX.accent1, "pairs stat");
  stat(s, 6.55, 2.75, 2.8, "±0.002", "3 個種子的標準差\nCGCNN 0.2622 ± 0.0021\nTransformer 0.3599 ± 0.0032", HEX.dk2, "seed stat");
  text(s, "三種子集成：CGCNN 0.241、Transformer 0.343", { x: 6.55, y: 4.45, w: 2.8, h: 0.55, fontSize: 11, color: C.text2 });
  s.addNotes("mp_gap 主結果，十萬筆晶體、五折、三個種子。CGCNN 0.262，Transformer 0.360，15 組配對全部 CGCNN 較低，差距遠大於種子間的標準差。比排行榜上 2019 年的 CGCNN 好，但仍落後 coGN 這類較新的圖網路。");
}

// 8. ablation + polymorphs
{
  const s = add("CONTENT", "結果");
  s.addText("主張 2：拿掉原子間距離，CGCNN 的優勢幾乎全部消失", { placeholder: "title" });
  s.addChart(pres.charts.BAR, [{ name: "MAE", labels: ["CGCNN（完整）", "CGCNN（距離換成常數）", "Transformer（只看組成）"], values: [0.2622, 0.3478, 0.3599] }], {
    x: 0.4, y: 1.15, w: 4.9, h: 3.0, barDir: "bar", catAxisOrientation: "maxMin", ...AX, chartColors: [HEX.accent1, HEX.accent3, HEX.accent2],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", valAxisMinVal: 0, valAxisMaxVal: 0.45, valAxisHidden: true,
    showLegend: false, showTitle: true, title: "mp_gap 測試 MAE（eV），五折 × 3 種子", barGapWidthPct: 45,
  });
  text(s, "消融 − 完整：+0.086 eV（15/15 組）\n消融 − Transformer：−0.012 eV（14/15 組）", { x: 0.6, y: 4.25, w: 4.7, h: 0.75, fontSize: 13, color: C.text1 });
  card(s, 5.6, 1.2, 3.9, 3.8, C.background2, "polymorph card");
  text(s, "同一化學式的不同晶型，誰能隙大？", { x: 5.8, y: 1.32, w: 3.55, h: 0.6, fontSize: 14, bold: true, color: C.text2 });
  stat(s, 5.8, 1.95, 1.7, "71.7%", "CGCNN 排對\n（84,775 對）", HEX.accent1, "poly cgcnn");
  stat(s, 7.6, 1.95, 1.8, "90.3%", "真值差 > 0.5 eV\n的 24,067 對", HEX.accent1, "poly big");
  text(s, "Transformer：100% 平手。只看化學式的模型在原理上分不出晶型。", { x: 5.8, y: 3.75, w: 3.55, h: 0.8, fontSize: 12, color: C.text1 });
  s.addNotes("距離消融：保留同樣的近鄰關係與模型，只把距離換成常數 4 埃。MAE 從 0.262 升到 0.348，幾乎回到 Transformer 的 0.360。所以 CGCNN 的優勢主要來自幾何距離，而不是圖網路架構。右邊是同組成不同晶型的排序，Transformer 一定平手，CGCNN 七成排對，能隙差距大時九成排對。");
}

// 9. four-task main table
{
  const s = add("CONTENT", "結果");
  s.addText("主張 3：結構在 MP 兩題有幫助；實驗兩題仍輸前輪", { placeholder: "title" });
  const hdr = { bold: true, color: HEX.lt1, fill: { color: HEX.dk2 }, fontSize: 12, valign: "middle", align: "right" };
  const cell = (t, o = {}) => ({ text: t, options: { fontSize: 12, color: HEX.dk1, align: "right", valign: "middle", ...o } });
  const best = { bold: true, color: HEX.accent1 };
  s.addTable([
    [{ text: "任務（指標）", options: { ...hdr, align: "left" } }, { text: "Transformer", options: hdr }, { text: "CGCNN", options: hdr }, { text: "本組前輪最佳", options: hdr }, { text: "神經網路 − 前輪", options: hdr }],
    [cell("mp_gap（MAE ↓）", { align: "left" }), cell("0.360 ± 0.003"), cell("0.262 ± 0.002", best), cell("0.479 樹"), cell("−0.217", best)],
    [cell("mp_is_metal（AUC ↑）", { align: "left" }), cell("0.947 ± 0.001"), cell("0.954 ± 0.001", best), cell("0.953 樹"), cell("+0.000 平手")],
    [cell("expt_gap（MAE ↓）", { align: "left" }), cell("0.450 ± 0.008"), cell("—"), cell("0.397 Zhuo", best), cell("+0.053", { color: HEX.accent5 })],
    [cell("expt_is_metal（AUC ↑）", { align: "left" }), cell("0.954 ± 0.002"), cell("—"), cell("0.973 樹", best), cell("−0.019", { color: HEX.accent5 })],
  ], { x: 0.5, y: 1.2, w: 9.0, colW: [2.4, 1.6, 1.6, 1.6, 1.8], rowH: 0.45, border: { type: "solid", pt: 0.5, color: "D5DAE3" }, fontFace: FONT });
  text(s, "± 為 3 個種子各自五折平均之間的標準差。實驗任務沒有晶體結構，所以只跑 Transformer。mp_is_metal：CGCNN 比 Transformer 高 0.007（15/15 組），但和樹模型的差距落在誤差內，報告為平手。",
    { x: 0.5, y: 3.6, w: 9.0, h: 0.7, fontSize: 12, color: C.text2 });
  text(s, "實驗資料只有約 4,600 筆；神經網路在小資料上沒有優勢。", { x: 0.5, y: 4.4, w: 9.0, h: 0.4, fontSize: 14, bold: true, color: C.text2 });
  s.addNotes("四個任務的主表，全部是事前規格內的結果。MP 兩題：結構有幫助，能隙大幅贏過前輪樹模型，金屬判別和樹模型平手。實驗兩題只有四千多筆，Transformer 從頭訓練輸給前輪的 Zhuo 方法與樹模型。差距在誤差內的我們直接報平手。");
}

// 10. narrow gap
{
  const s = add("CONTENT", "結果");
  s.addText("金屬判別：約三成窄能隙非金屬被判成金屬", { placeholder: "title" });
  s.addChart(pres.charts.BAR, [
    { name: "CGCNN", labels: ["0–0.5 eV", "0.5–3 eV", "> 3 eV"], values: [32.5, 4.5, 0.6] },
    { name: "Transformer", labels: ["0–0.5 eV", "0.5–3 eV", "> 3 eV"], values: [29.5, 4.3, 0.6] },
    { name: "前輪樹模型", labels: ["0–0.5 eV", "0.5–3 eV", "> 3 eV"], values: [24.1, 2.8, 0.1] },
  ], {
    x: 0.4, y: 1.15, w: 5.6, h: 3.9, barDir: "col", barGrouping: "clustered", ...AX, chartColors: [HEX.accent1, HEX.accent2, HEX.accent3],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisMinVal: 0, valAxisMaxVal: 38, valAxisHidden: true,
    showLegend: true, legendPos: "b", legendFontFace: "+mn-lt", legendFontSize: 11, legendColor: HEX.dk2,
    showTitle: true, title: "MP 非金屬被判成金屬的比例（%），依真實能隙分段", barGapWidthPct: 60,
  });
  card(s, 6.3, 1.2, 3.2, 3.8, C.background2, "threshold card");
  text(s, "在內驗證上調整門檻", { x: 6.5, y: 1.35, w: 2.9, h: 0.35, fontSize: 15, bold: true, color: C.text2 });
  s.addText(bullets([
    "最佳門檻多低於 0.5 → 判成金屬的變多",
    "平衡準確率 0.8936 → 0.8939，幾乎不變",
    "窄能隙誤判 32.5% → 35.2%，反而變差",
    "用能隙回歸 < t 判金屬更差（約 50%）",
  ], { fontSize: 12, color: HEX.dk1 }), { x: 6.5, y: 1.8, w: 2.9, h: 2.3, isTextBox: true, margin: 0, valign: "top" });
  text(s, "結論：不是門檻問題，是模型分不開窄能隙非金屬與金屬。", { x: 6.5, y: 4.1, w: 2.9, h: 0.8, fontSize: 12, bold: true, color: C.accent5 });
  s.addNotes("把真值是非金屬的材料依能隙分三段。能隙小於 0.5 eV 的，兩個神經網路約三成被判成金屬，比樹模型還多。我們試著在內驗證上調門檻，平衡準確率幾乎不變，窄能隙誤判反而增加。這是負面結果，代表要改的是模型或特徵，不是門檻。");
}

// 11. post-hoc extensions
{
  const s = add("CONTENT", "結果");
  s.addText("延伸：MP 預訓練改善實驗能隙，但主要來自重疊化學式", { placeholder: "title" });
  s.addChart(pres.charts.BAR, [
    { name: "從頭訓練", labels: ["化學式出現在 MP（2,822 筆）", "沒出現在 MP（1,782 筆）"], values: [0.471, 0.416] },
    { name: "MP 預訓練後微調", labels: ["化學式出現在 MP（2,822 筆）", "沒出現在 MP（1,782 筆）"], values: [0.336, 0.381] },
  ], {
    x: 0.4, y: 1.15, w: 5.3, h: 3.9, barDir: "col", barGrouping: "clustered", ...AX, chartColors: [HEX.accent3, HEX.accent2],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", valAxisMinVal: 0, valAxisMaxVal: 0.55, valAxisHidden: true,
    showLegend: true, legendPos: "b", legendFontFace: "+mn-lt", legendFontSize: 11, legendColor: HEX.dk2,
    showTitle: true, title: "expt_gap 測試 MAE（eV）", barGapWidthPct: 60,
  });
  card(s, 6.0, 1.2, 3.5, 1.75, C.background2, "transfer card");
  text(s, "expt_gap MAE 0.450 → 0.353", { x: 6.2, y: 1.32, w: 3.2, h: 0.4, fontSize: 15, bold: true, color: C.accent2 });
  text(s, "15/15 組改善，低於 Zhuo 的 0.397。但沒見過的化學式只改善 0.035 eV；金屬判別在沒見過的化學式上沒有改善。", { x: 6.2, y: 1.75, w: 3.15, h: 1.15, fontSize: 11 });
  card(s, 6.0, 3.1, 3.5, 1.9, C.background2, "cosine card");
  text(s, "訓練更久＋cosine 學習率", { x: 6.2, y: 3.22, w: 3.2, h: 0.4, fontSize: 15, bold: true, color: C.accent1 });
  text(s, "mp_gap CGCNN 0.262 → 0.235 eV（集成 0.215），其中約 0.02 來自訓練更久。CGCNN 仍以約 0.09 eV 領先，排名不變。", { x: 6.2, y: 3.65, w: 3.15, h: 1.3, fontSize: 11 });
  s.addNotes("這頁都是看過主結果之後才加做的，所以和主表分開。用 MP 預訓練再微調，實驗能隙 MAE 從 0.450 降到 0.353。但拆開看，改善大多來自 MP 裡出現過的化學式，等於把 DFT 知識帶過來；沒見過的化學式只改善 0.035。另外 CGCNN 訓練更久加 cosine 排程可以再降到 0.235，但排名不變。");
}

// =====================================================================
pres.addSection({ title: "收尾" });
// 12. limitations
{
  const s = add("CONTENT", "收尾");
  s.addText("限制：什麼會推翻這些主張？下一步怎麼測", { placeholder: "title" });
  const items = [
    ["機器差異", "同一折換一台 GPU，CGCNN 差到 0.015 eV。比小差距時只能用同一台機器的配對。", C.accent5],
    ["預算不對等", "每折只試 2 個學習率；排行榜方法多半調得更多。我們也已看過排行榜。", C.accent3],
    ["距離消融只有一種", "只試了常數 4 Å。若打亂距離或換常數後差距縮到 0.015 eV 內，主張 2 不成立。", C.accent3],
    ["外部資料", "MP 預訓練的改善大多來自重疊化學式；找全新材料時只預期約 0.035 eV。", C.accent2],
  ];
  items.forEach(([h, b, col], i) => {
    const x = 0.5 + (i % 2) * 4.6, y = 1.2 + Math.floor(i / 2) * 1.35;
    card(s, x, y, 4.4, 1.2, C.background2, `limit ${i}`);
    s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: y + 0.2, w: 0.3, h: 0.3, fill: { color: col }, line: { color: col }, objectName: `limit dot ${i}` });
    text(s, h, { x: x + 0.65, y: y + 0.15, w: 3.6, h: 0.38, fontSize: 14, bold: true, color: C.text2 });
    text(s, b, { x: x + 0.65, y: y + 0.52, w: 3.6, h: 0.65, fontSize: 11 });
  });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.5, y: 4.0, w: 9.0, h: 1.0, rectRadius: 0.08, fill: { color: HEX.dk2 }, line: { color: HEX.dk2 }, objectName: "next step" });
  text(s, "下一步實驗", { x: 0.75, y: 4.1, w: 2.0, h: 0.35, fontSize: 14, bold: true, color: C.background1 });
  text(s, "在 mp_is_metal 加入「能隙回歸」當輔助任務做多任務訓練，用窄能隙段的誤判率當主要指標，並在同一台機器上比較。",
    { x: 0.75, y: 4.45, w: 8.5, h: 0.5, fontSize: 12, color: "DCE4F0" });
  s.addNotes("四個可能推翻主張的情況，以及怎麼測。最大的實際問題是 CGCNN 在不同 GPU 上的結果差到 0.015 eV，所以小於這個量級的差距都不能下結論。下一步實驗針對窄能隙誤判。");
}

// 13. conclusion (kept on screen during Q&A)
{
  const s = add("TITLE_DARK", "收尾");
  s.addText("晶體結構讓 MP 能隙誤差降低 0.1 eV，而關鍵是原子間距離", { placeholder: "title" });
  s.addText("CGCNN 0.262 vs Transformer 0.360 eV（15/15 配對）；距離換成常數後回到 0.348 eV\n實驗任務資料少，神經網路要借助 MP 資料才追上樹模型", { placeholder: "body" });
  s.addChart(pres.charts.BAR, [{ name: "MAE", labels: ["CGCNN", "距離→常數", "Transformer", "前輪樹"], values: [0.2622, 0.3478, 0.3599, 0.4785] }], {
    x: 0.55, y: 3.65, w: 8.9, h: 1.45, barDir: "bar", chartColors: [HEX.accent1, HEX.accent3, HEX.accent2, HEX.accent4],
    catAxisLabelColor: "DCE4F0", catAxisLabelFontFace: "+mn-lt", catAxisLabelFontSize: 10, valAxisHidden: true,
    valGridLine: { style: "none" }, catGridLine: { style: "none" }, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000",
    dataLabelColor: "FFFFFF", dataLabelFontFace: "+mn-lt", dataLabelFontSize: 10, valAxisMinVal: 0, valAxisMaxVal: 0.55, showLegend: false,
    catAxisOrientation: "maxMin", barGapWidthPct: 30, catAxisLineShow: false,
  });
  s.addNotes("一句話結論，問答時停在這一頁。");
}

// =====================================================================
pres.addSection({ title: "備用頁" });
// B1 protocol
{
  const s = add("BACKUP", "備用頁");
  s.addText("切分、種子、超參數與選擇方式", { placeholder: "title" });
  const hdr = { bold: true, color: HEX.lt1, fill: { color: HEX.dk2 }, fontSize: 11, valign: "middle" };
  const r = (a, b) => [{ text: a, options: { fontSize: 11, bold: true, color: HEX.dk2 } }, { text: b, options: { fontSize: 11, color: HEX.dk1 } }];
  s.addTable([
    [{ text: "項目", options: hdr }, { text: "設定", options: hdr }],
    r("切分", "官方五折；每折訓練資料取 10% 內驗證（種子 5910；分類依標籤分層）"),
    r("學習率", "0.001、0.0003（種子 5910 先試），依內驗證選一個"),
    r("種子", "選定後加跑 5911、5912，共 3 個；報跨種子平均 ± 標準差"),
    r("訓練", "AdamW、batch 64、最多 80 epoch、耐心 10；保留內驗證最佳權重"),
    r("損失／選模指標", "回歸 L1 損失、內驗證 MAE；分類二元交叉熵、內驗證 ROC-AUC"),
    r("評分", "全部選模完成、封存權重後，對測試集一次產生預測"),
    r("CGCNN 圖", "8 Å 半徑、每原子最多 12 個近鄰、距離高斯展開、3 層卷積、64 維"),
    r("Transformer", "2 層、64 維、4 頭、dropout 0.1；元素向量＋原子分率，無位置編碼"),
    r("硬體", "RTX 3090 與 RTX 5070 Ti 筆電版；PyTorch 2.14.1+cu132"),
  ], { x: 0.5, y: 1.15, w: 9.0, colW: [1.9, 7.1], rowH: 0.36, border: { type: "solid", pt: 0.5, color: "D5DAE3" }, fill: { color: HEX.lt1 }, fontFace: FONT });
}

// B2 cross-machine
{
  const s = add("BACKUP", "備用頁");
  s.addText("同一折換機器、換裝置：CGCNN 差到 0.015 eV，排名不變", { placeholder: "title" });
  const hdr = { bold: true, color: HEX.lt1, fill: { color: HEX.dk2 }, fontSize: 11, valign: "middle", align: "right" };
  const c = (t, o = {}) => ({ text: t, options: { fontSize: 11, color: HEX.dk1, align: "right", ...o } });
  s.addTable([
    [{ text: "比較", options: { ...hdr, align: "left" } }, { text: "模型", options: { ...hdr, align: "left" } }, { text: "三種子 MAE（機器 1）", options: hdr }, { text: "三種子 MAE（B）", options: hdr }, { text: "平均差", options: hdr }],
    [c("第 2 折：A GPU vs B GPU", { align: "left" }), c("Transformer", { align: "left" }), c("0.354 / 0.355 / 0.354"), c("0.354 / 0.356 / 0.356"), c("−0.002")],
    [c("", { align: "left" }), c("CGCNN", { align: "left" }), c("0.279 / 0.264 / 0.270"), c("0.255 / 0.255 / 0.257"), c("+0.015", { color: HEX.accent5, bold: true })],
    [c("第 0 折：C CPU vs B GPU", { align: "left" }), c("Transformer", { align: "left" }), c("0.354 / 0.354 / 0.349"), c("0.348 / 0.353 / 0.363"), c("−0.002")],
    [c("", { align: "left" }), c("CGCNN", { align: "left" }), c("0.273 / 0.296 / 0.259"), c("0.260 / 0.253 / 0.265"), c("+0.016", { color: HEX.accent5, bold: true })],
  ], { x: 0.5, y: 1.2, w: 9.0, colW: [2.3, 1.3, 2.0, 2.0, 1.4], rowH: 0.42, border: { type: "solid", pt: 0.5, color: "D5DAE3" }, fill: { color: HEX.lt1 }, fontFace: FONT });
  s.addText(bullets([
    "輸入檔 SHA-256 相同；差異來自浮點運算順序與 CUDA 聚合不保證可重現，小差異會改變早停時間點",
    "C 機的種子 5911 在第 38 個 epoch 就早停，是第 0 折差距的主因",
    "差距只有 CGCNN 與 Transformer 差距（0.098 eV）的六分之一",
  ], { fontSize: 12, color: HEX.dk1 }), { x: 0.5, y: 3.5, w: 9.0, h: 1.5, isTextBox: true, margin: 0, valign: "top" });
}

// B3 extended training
{
  const s = add("BACKUP", "備用頁");
  s.addText("延伸：訓練更久與 cosine 排程的配對比較（mp_gap）", { placeholder: "title" });
  const hdr = { bold: true, color: HEX.lt1, fill: { color: HEX.dk2 }, fontSize: 11, valign: "middle", align: "right" };
  const c = (t, o = {}) => ({ text: t, options: { fontSize: 11, color: HEX.dk1, align: "right", ...o } });
  s.addTable([
    [{ text: "設定", options: { ...hdr, align: "left" } }, { text: "epoch 上限／耐心", options: hdr }, { text: "CGCNN", options: hdr }, { text: "Transformer", options: hdr }],
    [c("主結果（固定學習率）", { align: "left" }), c("80 / 10"), c("0.2622 ± 0.0021"), c("0.3599 ± 0.0032")],
    [c("延長訓練（從第 80 epoch 接續）", { align: "left" }), c("200 / 20"), c("0.2422 ± 0.0023"), c("0.3393 ± 0.0020")],
    [c("cosine 學習率（從頭訓練）", { align: "left" }), c("150 / 30"), c("0.2352 ± 0.0011", { bold: true, color: HEX.accent1 }), c("0.3242 ± 0.0039", { bold: true })],
  ], { x: 0.5, y: 1.2, w: 9.0, colW: [3.3, 1.8, 1.95, 1.95], rowH: 0.42, border: { type: "solid", pt: 0.5, color: "D5DAE3" }, fill: { color: HEX.lt1 }, fontFace: FONT });
  s.addText(bullets([
    "延長 − 主結果：CGCNN −0.020（15/15）、Transformer −0.021（15/15）",
    "cosine − 延長：CGCNN −0.007（14/15）、Transformer −0.015（11/15，不穩定）",
    "cosine 版 CGCNN 集成 0.215 eV，略低於排行榜 MODNet（0.220），仍落後 ALIGNN（0.186）與 coGN（0.156）",
  ], { fontSize: 12, color: HEX.dk1 }), { x: 0.5, y: 3.15, w: 9.0, h: 1.8, isTextBox: true, margin: 0, valign: "top" });
}

// B4 failures found and fixed
{
  const s = add("BACKUP", "備用頁");
  s.addText("發現並修正的問題", { placeholder: "title" });
  const items = [
    ["回歸輸出負能隙", "第一輪樹模型有 692 筆預測為負值；保留原始輸出計算 MAE，並確認沒有進入篩選名單。"],
    ["材料 ID 格式", "mp_gap 預測檔原本寫成 mb-mp-gap-3；改成官方 mb-mp-gap-000003 後重新產生，MAE 差異 < 10⁻⁷ eV。"],
    ["跨機器換行字元", "Windows 的 git 自動轉換換行，使交付檔雜湊不符；比對前統一換行字元後確認一致。"],
    ["訓練被系統重開機中斷", "Windows Update 在凌晨重開機；訓練程式每步固定種子並定期存檔，從存檔接續完成。"],
    ["近鄰同距離的排序", "同一折在兩台機器建圖，約 3,000 萬條邊中有 3 條順序不同（距離相同）；正式結果統一用同一份檔案。"],
  ];
  items.forEach(([h, b], i) => {
    const y = 1.15 + i * 0.78;
    card(s, 0.5, y, 9.0, 0.68, C.background1, `fix ${i}`);
    text(s, h, { x: 0.7, y: y + 0.1, w: 2.4, h: 0.5, fontSize: 13, bold: true, color: C.text2, valign: "middle" });
    text(s, b, { x: 3.2, y: y + 0.1, w: 6.1, h: 0.5, fontSize: 11, valign: "middle" });
  });
}

// B5 AI usage + reproducibility
{
  const s = add("BACKUP", "備用頁");
  s.addText("AI 工具的使用與重現材料", { placeholder: "title" });
  card(s, 0.5, 1.2, 4.35, 2.6, C.background1, "ai card");
  text(s, "AI 工具做了什麼", { x: 0.7, y: 1.35, w: 4, h: 0.35, fontSize: 15, bold: true, color: C.text2 });
  s.addText(bullets([
    "第一、二輪：OpenAI Codex 協助文獻調查、資料核對、程式實作與報告整理",
    "第三輪：Claude 撰寫訓練、評分與分析程式，分派兩台 GPU 訓練並彙整報告",
    "實驗設計、延伸實驗的取捨與結論由組員審閱決定",
  ], { fontSize: 12, color: HEX.dk1 }), { x: 0.7, y: 1.8, w: 4.0, h: 1.9, isTextBox: true, margin: 0, valign: "top" });
  card(s, 5.15, 1.2, 4.35, 2.6, C.background1, "repro card");
  text(s, "重現材料", { x: 5.35, y: 1.35, w: 4, h: 0.35, fontSize: 15, bold: true, color: C.text2 });
  s.addText(bullets([
    "程式、各階段報告與指標摘要都在 repo 的 final_project/",
    "所有種子（5910–5912）、切分與資料 SHA-256 都有紀錄",
    "待補：uv.lock 環境鎖檔，以及在乾淨環境從頭跑到底一次",
  ], { fontSize: 12, color: HEX.dk1 }), { x: 5.35, y: 1.8, w: 4.0, h: 1.9, isTextBox: true, margin: 0, valign: "top" });
}

(async () => {
  require("fs").mkdirSync(path.dirname(OUT), { recursive: true });
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT, n, "slides");
})();
