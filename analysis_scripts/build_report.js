// Builds the interim report .docx from typed blocks. Usage: node build_report.js <out.docx> <resultsDir>
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, ShadingType,
  AlignmentType, LevelFormat, HeadingLevel, BorderStyle, ImageRun, Footer, PageNumber,
  TableOfContents, PageBreak,
} = require("docx");

const out = process.argv[2];
const resultsDir = process.argv[3];
const FONT = "Times New Roman";
const blocks = [
  ...require("./content_static.js").blocks,
  ...require("./content_results.js").build(resultsDir),
  ...require("./content_tail.js").blocks,
];

const border = { style: BorderStyle.SINGLE, size: 4, color: "999999" };
const borders = { top: border, bottom: border, left: border, right: border };

function run(text, opts = {}) { return new TextRun({ text, font: FONT, size: opts.size || 24, ...opts }); }

function para(text, opts = {}) {
  return new Paragraph({
    spacing: { after: 140, line: 300 }, alignment: AlignmentType.JUSTIFIED,
    children: [run(text)], ...opts,
  });
}

function cell(text, w, head) {
  return new TableCell({
    borders, width: { size: w, type: WidthType.DXA },
    shading: head ? { fill: "D9E2F3", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 60, bottom: 60, left: 90, right: 90 },
    children: [new Paragraph({ children: [run(String(text), { size: 18, bold: !!head })] })],
  });
}

function table(b) {
  const total = b.widths.reduce((a, c) => a + c, 0);
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: b.widths,
    rows: [
      new TableRow({ tableHeader: true, children: b.cols.map((c, i) => cell(c, b.widths[i], true)) }),
      ...b.rows.map((r) => new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, b.widths[i], false)) })),
    ],
  });
}

function image(b) {
  const data = fs.readFileSync(path.join(resultsDir, b.file));
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 },
      children: [new ImageRun({ type: "png", data, transformation: { width: b.w, height: b.h }, altText: { title: b.caption, description: b.caption, name: b.file } })],
    }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: [run(b.caption, { size: 20, italics: true })] }),
  ];
}

const body = [];
for (const b of blocks) {
  if (b.type === "h1") body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: b.text, font: FONT })] }));
  else if (b.type === "h2") body.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: b.text, font: FONT })] }));
  else if (b.type === "p") body.push(para(b.text));
  else if (b.type === "caption") body.push(new Paragraph({ spacing: { before: 120, after: 80 }, keepNext: true, children: [run(b.text, { size: 20, italics: true })] }));
  else if (b.type === "bullets") b.items.forEach((t) => body.push(new Paragraph({ numbering: { reference: "bl", level: 0 }, spacing: { after: 80, line: 290 }, alignment: AlignmentType.JUSTIFIED, children: [run(t)] })));
  else if (b.type === "table") { body.push(table(b)); body.push(new Paragraph({ spacing: { after: 160 }, children: [] })); }
  else if (b.type === "image") body.push(...image(b));
  else if (b.type === "pagebreak") body.push(new Paragraph({ children: [new PageBreak()] }));
}

// ---- cover page ----
const center = (text, size, bold, after = 160, extra = {}) =>
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after }, children: [run(text, { size, bold, ...extra })] });
const cover = [
  center("School of Software Engineering: Intelligent Systems", 26, false, 600),
  center("Stock Market Trend Prediction Using ML Models with Psychological Factors", 40, true, 240),
  new Paragraph({ alignment: AlignmentType.CENTER, bidirectional: true, spacing: { after: 600 },
    children: [new TextRun({ text: "חיזוי מגמות בשוק ההון באמצעות מודלי למידת מכונה וגורמים פסיכולוגיים", font: FONT, size: 32, bold: true, rightToLeft: true })] }),
  center("Final Project Interim Report", 32, false, 900),
  center("Student name: Ben Gornizky", 26, false, 120),
  center("Supervisor: Dr. Ami Hauptman", 26, false, 120),
  center("Advisor: ", 26, false, 120),
  center("Date: 19.11.2026", 26, false, 120),
  new Paragraph({ children: [new PageBreak()] }),
];

const toc = [
  new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: "Table of Contents", font: FONT })] }),
  new TableOfContents("Table of Contents", { hyperlink: true, headingStyleRange: "1-2" }),
  new Paragraph({ children: [new PageBreak()] }),
];

const doc = new Document({
  features: { updateFields: true },
  styles: {
    default: { document: { run: { font: FONT, size: 24 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 30, bold: true }, paragraph: { spacing: { before: 360, after: 160 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 26, bold: true }, paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bl", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1134, bottom: 1134, left: 1701, right: 1134 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 20 })] })] }) },
    children: [...cover, ...toc, ...body],
  }],
});

Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(out, buf); console.log("wrote", out, buf.length); });
