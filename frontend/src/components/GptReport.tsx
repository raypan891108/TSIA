import { useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import ReactMarkdown from 'react-markdown'
import {
  Document, Packer, Paragraph, TextRun, HeadingLevel,
  AlignmentType, BorderStyle, Table, TableRow, TableCell,
  WidthType,
} from 'docx'
import { saveAs } from 'file-saver'
import { getReport, generateReport, listReports, type ReportDetail } from '../api/gpt'

interface Props {
  stockCode: string
}

// ── Markdown → docx paragraphs ───────────────────────────────
function mdToDocx(md: string): Paragraph[] {
  const paragraphs: Paragraph[] = []

  for (const raw of md.split('\n')) {
    const line = raw.trimEnd()

    // Heading 1~3
    const hm = line.match(/^(#{1,3})\s+(.+)/)
    if (hm) {
      const level = [HeadingLevel.HEADING_1, HeadingLevel.HEADING_2, HeadingLevel.HEADING_3][hm[1].length - 1]
      paragraphs.push(new Paragraph({ text: hm[2], heading: level }))
      continue
    }

    // Horizontal rule
    if (/^---+$/.test(line)) {
      paragraphs.push(new Paragraph({
        border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: 'CCCCCC' } },
        spacing: { before: 120, after: 120 },
      }))
      continue
    }

    // Unordered list
    const ulm = line.match(/^[-*]\s+(.+)/)
    if (ulm) {
      paragraphs.push(new Paragraph({ text: ulm[1], bullet: { level: 0 } }))
      continue
    }

    // Ordered list
    const olm = line.match(/^\d+\.\s+(.+)/)
    if (olm) {
      paragraphs.push(new Paragraph({ text: olm[1], numbering: { reference: 'default-numbering', level: 0 } }))
      continue
    }

    // Blank line
    if (line === '') {
      paragraphs.push(new Paragraph({ text: '' }))
      continue
    }

    // Normal paragraph (parse inline bold/italic)
    paragraphs.push(new Paragraph({ children: parseInline(line) }))
  }

  return paragraphs
}

// Parse **bold**, *italic*, `code` within a single line
function parseInline(text: string): TextRun[] {
  const runs: TextRun[] = []
  // Combined regex: **bold**, *italic*, `code`
  const re = /(\*\*(.+?)\*\*|\*(.+?)\*|`(.+?)`)/g
  let last = 0
  let m: RegExpExecArray | null

  while ((m = re.exec(text)) !== null) {
    if (m.index > last) runs.push(new TextRun({ text: text.slice(last, m.index) }))
    if (m[2]) runs.push(new TextRun({ text: m[2], bold: true }))
    else if (m[3]) runs.push(new TextRun({ text: m[3], italics: true }))
    else if (m[4]) runs.push(new TextRun({ text: m[4], font: 'Courier New', size: 18 }))
    last = m.index + m[0].length
  }

  if (last < text.length) runs.push(new TextRun({ text: text.slice(last) }))
  return runs.length ? runs : [new TextRun({ text })]
}

// ── Component ────────────────────────────────────────────────
export default function GptReport({ stockCode }: Props) {
  const qc = useQueryClient()
  const [generating, setGenerating] = useState(false)
  const [genError, setGenError]     = useState('')
  const [selectedDate, setSelectedDate] = useState<string | undefined>()

  const { data: allReports } = useQuery({
    queryKey: ['gpt-reports-dates', stockCode],
    queryFn: () => listReports({ stock_code: stockCode, limit: 100 }),
  })
  const availableDates = allReports?.reports.map(r => r.date) ?? []

  const { data: report, isLoading, error } = useQuery<ReportDetail>({
    queryKey: ['gpt-report', stockCode, selectedDate],
    queryFn: () => getReport(stockCode, selectedDate),
    retry: false,
  })

  const generate = useMutation({
    mutationFn: () => generateReport(stockCode),
    onMutate: () => { setGenerating(true); setGenError('') },
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['gpt-report', stockCode] })
      qc.invalidateQueries({ queryKey: ['gpt-reports-dates', stockCode] })
      setSelectedDate(undefined)
      setGenerating(false)
    },
    onError: (e: any) => { setGenError(e.response?.data?.detail ?? '分析失敗'); setGenerating(false) },
  })

  if (isLoading) {
    return <div className="flex justify-center py-8"><div className="w-6 h-6 border-4 border-blue-600 border-t-transparent rounded-full animate-spin" /></div>
  }

  const notFound = (error as any)?.response?.status === 404

  async function downloadDocx() {
    if (!report) return

    // Cover info table
    const infoTable = new Table({
      width: { size: 100, type: WidthType.PERCENTAGE },
      rows: [
        new TableRow({ children: [
          new TableCell({ children: [new Paragraph({ children: [new TextRun({ text: '股票名稱', bold: true })] })] }),
          new TableCell({ children: [new Paragraph({ text: `${report.stock_name}（${report.stock_code}）` })] }),
        ]}),
        new TableRow({ children: [
          new TableCell({ children: [new Paragraph({ children: [new TextRun({ text: '分析日期', bold: true })] })] }),
          new TableCell({ children: [new Paragraph({ text: report.date })] }),
        ]}),
        new TableRow({ children: [
          new TableCell({ children: [new Paragraph({ children: [new TextRun({ text: '分析模型', bold: true })] })] }),
          new TableCell({ children: [new Paragraph({ text: report.model })] }),
        ]}),
      ],
    })

    const doc = new Document({
      numbering: {
        config: [{
          reference: 'default-numbering',
          levels: [{ level: 0, format: 'decimal', text: '%1.', alignment: AlignmentType.LEFT }],
        }],
      },
      sections: [{
        children: [
          new Paragraph({
            text: `${report.stock_name}（${report.stock_code}）GPT 分析報告`,
            heading: HeadingLevel.TITLE,
            spacing: { after: 200 },
          }),
          infoTable,
          new Paragraph({ text: '', spacing: { after: 200 } }),
          ...mdToDocx(report.report),
        ],
      }],
    })

    const blob = await Packer.toBlob(doc)
    saveAs(blob, `${report.stock_name}_${report.stock_code}_${report.date}.docx`)
  }

  return (
    <div>
      <div className="flex items-center justify-between mb-4 flex-wrap gap-3">
        <div className="flex items-center gap-3">
          {availableDates.length > 1 && (
            <select
              value={selectedDate ?? availableDates[0]}
              onChange={e => setSelectedDate(e.target.value)}
              className="border border-slate-300 rounded-lg px-3 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500 bg-white"
            >
              {availableDates.map(d => (
                <option key={d} value={d}>{d}</option>
              ))}
            </select>
          )}
          <div className="text-sm text-slate-500">
            {report && (
              <>{report.model} · {(report.usage.prompt_tokens + report.usage.completion_tokens).toLocaleString()} tokens</>
            )}
          </div>
        </div>
        <div className="flex items-center gap-2">
          {report && (
            <button
              onClick={downloadDocx}
              title="下載 Word 報告（.docx）"
              className="flex items-center gap-1.5 px-3 py-1.5 border border-slate-300 hover:border-slate-400 text-slate-600 hover:text-slate-800 text-sm font-medium rounded-lg bg-white transition"
            >
              <svg xmlns="http://www.w3.org/2000/svg" className="w-4 h-4" viewBox="0 0 20 20" fill="currentColor">
                <path fillRule="evenodd" d="M3 17a1 1 0 011-1h12a1 1 0 110 2H4a1 1 0 01-1-1zm3.293-7.707a1 1 0 011.414 0L9 10.586V3a1 1 0 112 0v7.586l1.293-1.293a1 1 0 111.414 1.414l-3 3a1 1 0 01-1.414 0l-3-3a1 1 0 010-1.414z" clipRule="evenodd" />
              </svg>
              下載 Word
            </button>
          )}
          <button
            onClick={() => generate.mutate()}
            disabled={generating}
            className="flex items-center gap-2 px-4 py-1.5 bg-blue-600 hover:bg-blue-700 disabled:bg-blue-300 text-white text-sm font-medium rounded-lg transition"
          >
            {generating ? (
              <><div className="w-3.5 h-3.5 border-2 border-white border-t-transparent rounded-full animate-spin" /> 分析中…</>
            ) : (notFound ? '產生分析' : '重新分析')}
          </button>
        </div>
      </div>

      {genError && (
        <div className="mb-4 px-4 py-3 bg-red-50 border border-red-200 text-red-700 text-sm rounded-lg">{genError}</div>
      )}

      {notFound && !generating ? (
        <div className="py-12 text-center text-slate-400">
          <div className="text-4xl mb-3">🤖</div>
          <p>尚無分析報告，點擊「產生分析」開始</p>
        </div>
      ) : report ? (
        <div className="prose prose-slate prose-sm max-w-none">
          <ReactMarkdown>{report.report}</ReactMarkdown>
        </div>
      ) : null}
    </div>
  )
}
