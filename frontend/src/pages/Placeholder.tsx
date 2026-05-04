interface Props { title: string; description: string }

export default function Placeholder({ title, description }: Props) {
  return (
    <div className="p-8">
      <h1 className="text-2xl font-bold text-slate-800 mb-2">{title}</h1>
      <p className="text-slate-500">{description}</p>
      <div className="mt-8 bg-white rounded-xl border border-dashed border-slate-300 p-12 text-center text-slate-400">
        🚧 此頁面開發中
      </div>
    </div>
  )
}
