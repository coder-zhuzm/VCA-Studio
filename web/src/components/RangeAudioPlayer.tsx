import { Button, Space, Switch, Tag, Typography } from 'antd'
import { useState } from 'react'

interface RangeAudioPlayerProps {
  label: string
  src: string | null
  accentColor?: string
  defaultLoop?: boolean
  downloadName?: string
}

/**
 * Studio Track Strip powered by HTTP Range streaming (206 Partial Content).
 * Zero Base64 strings in memory (Red Line #3).
 */
export function RangeAudioPlayer({
  label,
  src,
  accentColor = '#10b981',
  defaultLoop = false,
  downloadName,
}: RangeAudioPlayerProps) {
  const [loop, setLoop] = useState(defaultLoop)

  if (!src) {
    return (
      <div className="studio-track-strip" style={{ opacity: 0.55 }}>
        <Space size={8}>
          <span
            style={{
              width: 8,
              height: 8,
              borderRadius: '50%',
              background: '#475569',
              display: 'inline-block',
            }}
          />
          <Typography.Text style={{ fontSize: 13, color: '#94a3b8' }}>{label}</Typography.Text>
        </Space>
        <Tag bordered={false} style={{ margin: 0 }}>
          未生成
        </Tag>
      </div>
    )
  }

  return (
    <div className="studio-track-strip">
      <Space size={8} style={{ minWidth: 115 }}>
        <span
          style={{
            width: 8,
            height: 8,
            borderRadius: '50%',
            background: accentColor,
            boxShadow: `0 0 8px ${accentColor}`,
            display: 'inline-block',
          }}
        />
        <Typography.Text strong style={{ fontSize: 13 }}>
          {label}
        </Typography.Text>
      </Space>

      <audio className="studio-audio" controls preload="metadata" loop={loop} src={src} />

      <Space size={8}>
        <Space size={4}>
          <Typography.Text type="secondary" style={{ fontSize: 11 }}>
            循环
          </Typography.Text>
          <Switch size="small" checked={loop} onChange={setLoop} />
        </Space>
        {downloadName && (
          <Button size="small" type="text" href={src} download={downloadName}>
            下载
          </Button>
        )}
      </Space>
    </div>
  )
}
