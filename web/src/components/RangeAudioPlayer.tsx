import { Space, Switch, Typography } from 'antd'
import { useState } from 'react'

interface RangeAudioPlayerProps {
  label: string
  src: string | null
  defaultLoop?: boolean
}

/**
 * Pure HTTP Range streaming audio player (206 Partial Content).
 * Zero Base64 strings in memory (Red Line #3).
 */
export function RangeAudioPlayer({ label, src, defaultLoop = false }: RangeAudioPlayerProps) {
  const [loop, setLoop] = useState(defaultLoop)

  if (!src) {
    return (
      <Typography.Text type="secondary" style={{ fontSize: 12 }}>
        {label}：暂无音频
      </Typography.Text>
    )
  }

  return (
    <Space align="center" size={10} wrap>
      <Typography.Text strong style={{ fontSize: 13 }}>
        {label}
      </Typography.Text>
      <audio controls preload="metadata" loop={loop} src={src} style={{ height: 34 }} />
      <Space size={4}>
        <Typography.Text type="secondary" style={{ fontSize: 12 }}>
          循环
        </Typography.Text>
        <Switch size="small" checked={loop} onChange={setLoop} />
      </Space>
    </Space>
  )
}
