import { ArrowLeft } from 'lucide-react'
import { Link, useParams } from 'react-router-dom'
import { useV3Store } from '../store/useV3Store'

export function V3Review() {
  const { coverId } = useParams<{ coverId?: string }>()
  const covers = useV3Store((s) => s.covers)
  const target = coverId ? covers.find((c) => c.id === coverId) : covers[0]

  return (
    <div className="space-y-6">
      <div className="flex items-center gap-3">
        <Link to="/queue" className="text-[#8b94ab] hover:text-white">
          <ArrowLeft className="h-5 w-5" />
        </Link>
        <h1 className="m-0 text-2xl font-semibold text-white">
          {target ? target.title : '精修台'}
        </h1>
      </div>
      <div className="v3-card p-6 text-sm text-[#8b94ab]">
        精修台初始化中（将在 M3-03 接入同时间轴 A/B 试听、波形、Canvas F0 与快捷键）。
      </div>
    </div>
  )
}
