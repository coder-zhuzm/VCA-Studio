import { Button, Space, Typography } from 'antd'
import { useState } from 'react'
import { getProjectAudioUrl } from '../api/v2'

type Kind = 'final' | 'ai_vocal' | 'instrumental'

const LABEL: Record<Kind, string> = {
  final: '成品',
  ai_vocal: 'AI 干声',
  instrumental: '伴奏',
}

/**
 * Streaming HTTP Range audio preview (Red Line #3: zero Base64 bridging).
 */
export function WorkAudioPreview({ workId, kinds }: { workId: string; kinds: Kind[] }) {
  const [src, setSrc] = useState('')
  const [label, setLabel] = useState('')

  function play(kind: Kind) {
    const mapped = kind === 'ai_vocal' ? 'rendered_lead_vocal' : kind
    setSrc(getProjectAudioUrl(workId, mapped, Date.now()))
    setLabel(LABEL[kind])
  }

  return (
    <Space direction="vertical" style={{ width: '100%' }} size="small">
      <Space wrap>
        {kinds.map((kind) => (
          <Button key={kind} size="small" onClick={() => play(kind)}>
            试听{LABEL[kind]}
          </Button>
        ))}
      </Space>
      {src ? (
        <>
          <Typography.Text type="secondary">{label}</Typography.Text>
          <audio controls preload="metadata" src={src} style={{ width: '100%' }} />
        </>
      ) : (
        <Typography.Text type="secondary">点击上方按钮通过 HTTP Range 流式试听。</Typography.Text>
      )}
    </Space>
  )
}
