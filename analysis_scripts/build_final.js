// Builds the final thesis .docx. Usage: node build_final.js <out.docx> <raw_runs_dir>
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, ShadingType,
  AlignmentType, LevelFormat, HeadingLevel, BorderStyle, ImageRun, Footer, PageNumber,
  TableOfContents, PageBreak, Bookmark, PageReference, NumberFormat, TabStopType, LeaderType,
} = require("docx");

const out = process.argv[2];
const dir = process.argv[3];
const FONT = "Times New Roman";
const FB = require("./final_front.js").build(dir);
const front = FB.front, back = FB.back;
const blocks = [
  ...require("./final_static.js").blocks,
  ...require("./final_results.js").build(dir),
  ...require("./final_tail.js").build(dir),
];

const border = { style: BorderStyle.SINGLE, size: 4, color: "999999" };
const borders = { top: border, bottom: border, left: border, right: border };
const run = (text, o = {}) => new TextRun({ text, font: FONT, size: o.size || 24, ...o });
const para = (text, o = {}) => new Paragraph({ spacing: { after: 140, line: 360 }, alignment: AlignmentType.JUSTIFIED, children: [run(text)], ...o });
const rtl = (text, o = {}) => new Paragraph({ bidirectional: true, alignment: o.align || AlignmentType.BOTH, spacing: { after: o.after ?? 140, line: 360 },
  children: [new TextRun({ text: text.replace(/([,;:)])(?=\s)/g, "$1‏").replace(/(\s)\(/g, "$1‏("), font: FONT, size: o.size || 24, bold: !!o.bold, rightToLeft: true })] });

function cell(text, w, head) {
  return new TableCell({
    borders, width: { size: w, type: WidthType.DXA },
    shading: head ? { fill: "D9E2F3", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 50, bottom: 50, left: 80, right: 80 },
    children: [new Paragraph({ children: [run(String(text), { size: 18, bold: !!head })] })],
  });
}
function table(b) {
  const total = b.widths.reduce((a, c) => a + c, 0);
  const scale = total > 9000 ? 9000 / total : 1;
  const ws = b.widths.map((w) => Math.round(w * scale));
  return new Table({
    width: { size: ws.reduce((a, c) => a + c, 0), type: WidthType.DXA }, columnWidths: ws,
    rows: [
      new TableRow({ tableHeader: true, children: b.cols.map((c, i) => cell(c, ws[i], true)) }),
      ...b.rows.map((r) => new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, ws[i], false)) })),
    ],
  });
}
function image(b) {
  const data = fs.readFileSync(path.join(dir, b.file));
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 }, keepNext: true,
      children: [new ImageRun({ type: "png", data, transformation: { width: b.w, height: b.h }, altText: { title: b.caption, description: b.caption, name: path.basename(b.file) } })] }),
    capPara(b.caption, true),
  ];
}
let capN = 0;
const capId = new Map();
const idFor = (text) => { if (!capId.has(text)) capId.set(text, `cap${++capN}`); return capId.get(text); };
const capPara = (text, center) => new Paragraph({ alignment: center ? AlignmentType.CENTER : undefined, spacing: center ? { after: 200 } : { before: 120, after: 80 }, keepNext: !center,
  children: [new Bookmark({ id: idFor(text), children: [run(text, { size: 20, italics: true })] })] });
function listOf(kind) {
  const items = [];
  for (const b of blocks) {
    const t = kind === "fig" ? (b.type === "image" ? b.caption : null) : (b.type === "caption" ? b.text : null);
    if (t) items.push(t);
  }
  return items.map((t) => new Paragraph({ spacing: { after: 60 }, tabStops: [{ type: TabStopType.RIGHT, position: 9000, leader: LeaderType.DOT }],
    children: [run(t.replace(/^((?:Table|Figure) \d+\.\d+\.\s*[^.]{0,110}).*$/, "$1"), { size: 22 }), run("	", { size: 22 }), new PageReference(idFor(t))] }));
}
function render(bs) {
  const body = [];
  for (const b of bs) {
    if (b.type === "h1") body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: !b.noBreak && body.length > 0, children: [new TextRun({ text: b.text, font: FONT })] }));
    else if (b.type === "h2") body.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: b.text, font: FONT })] }));
    else if (b.type === "p") body.push(para(b.text));
    else if (b.type === "rtl") body.push(rtl(b.text, b));
    else if (b.type === "center") body.push(new Paragraph({ alignment: AlignmentType.CENTER, bidirectional: !!b.rtl, spacing: { after: b.after ?? 160 },
      children: [new TextRun({ text: b.text, font: FONT, size: b.size || 24, bold: !!b.bold, rightToLeft: !!b.rtl })] }));
    else if (b.type === "caption") body.push(capPara(b.text, false));
    else if (b.type === "h1rtl") body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: body.length > 0, bidirectional: true, alignment: AlignmentType.RIGHT, children: [new TextRun({ text: b.text, font: FONT, rightToLeft: true })] }));
    else if (b.type === "lof" || b.type === "lot") {
      body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new TextRun({ text: b.type === "lof" ? "List of Figures" : "List of Tables", font: FONT })] }));
      body.push(...listOf(b.type === "lof" ? "fig" : "tab"));
    }
    else if (b.type === "bullets") b.items.forEach((t) => body.push(new Paragraph({ numbering: { reference: "bl", level: 0 }, spacing: { after: 80, line: 340 }, alignment: AlignmentType.JUSTIFIED, children: [run(t)] })));
    else if (b.type === "table") { body.push(table(b)); body.push(new Paragraph({ spacing: { after: 160 }, children: [] })); }
    else if (b.type === "image") body.push(...image(b));
    else if (b.type === "pagebreak") body.push(new Paragraph({ children: [new PageBreak()] }));
    else if (b.type === "toc") {
      body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new TextRun({ text: "Table of Contents", font: FONT })] }));
      body.push(new TableOfContents("Table of Contents", { hyperlink: true, headingStyleRange: "1-2" }));
    }
  }
  return body;
}

// A4; margins: 3 cm binding (left), 2 cm elsewhere. Front matter in roman numerals, body from 1.
const PG = (fmt) => ({ size: { width: 11906, height: 16838 }, margin: { top: 1134, bottom: 1134, left: 1701, right: 1134 }, pageNumbers: { start: 1, formatType: fmt } });
const FOOT = () => new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 20 })] })] });
const doc = new Document({
  features: { updateFields: true },
  styles: {
    default: { document: { run: { font: FONT, size: 24 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 32, bold: true }, paragraph: { spacing: { before: 240, after: 200 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 26, bold: true }, paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bl", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] }] },
  sections: [
    { properties: { page: PG(NumberFormat.LOWER_ROMAN) }, footers: { default: FOOT() }, children: render(front) },
    { properties: { page: PG(NumberFormat.DECIMAL) }, footers: { default: FOOT() }, children: render(blocks) },
    { properties: { page: { ...PG(NumberFormat.DECIMAL), pageNumbers: undefined } }, footers: { default: new Footer({ children: [] }) }, children: render(back) },
  ],
});
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(out, buf); console.log("wrote", out, buf.length); });
