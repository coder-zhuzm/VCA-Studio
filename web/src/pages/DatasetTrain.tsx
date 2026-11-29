import {
  Alert,
  Button,
  Card,
  Col,
  Divider,
  Input,
  InputNumber,
  Progress,
  Row,
  Select,
  Space,
  Switch,
  Table,
  Tag,
  Typography,
  Upload,
  message,
} from 'antd'
import { useEffect, useState } from 'react'
import {
  type DatasetFile,
  type DatasetRecord,
  type JobRecord,
  type ModelRecord,
  subscribeJobs,
  v2Api,
} from '../api/v2'

const TAG_OPTIONS: Array<{ value: DatasetFile['tag']; label: string; color: string }> = [
  { value: 'song_low', label: '低音歌曲 (song_low)', color: 'geekblue' },
  { value: 'song_mid', label: '中音歌曲 (song_mid)', color: 'green' },
  { value: 'song_high', label: '高音歌曲 (song_high)', color: 'volcano' },
  { value: 'speech', label: '普通话朗读 (speech ≤20%)', color: 'gold' },
]

export function DatasetTrain() {
  const [datasets, setDatasets] = useState<DatasetRecord[]>([])
  const [models, setModels] = useState<ModelRecord[]>([])
  const [selectedId, setSelectedId] = useState<string>('')
  const [newName, setNewName] = useState('')
  const [uploadTag, setUploadTag] = useState<DatasetFile['tag']>('song_mid')
  const [unlockSpeechCap, setUnlockSpeechCap] = useState(false)
  const [epochs, setEpochs] = useState(250)
  const [sampleRate, setSampleRate] = useState(48000)
  const [activeJob, setActiveJob] = useState<JobRecord | null>(null)

  const refresh = async () => {
    try {
      const [dsRes, mdlRes] = await Promise.all([v2Api.listDatasets(), v2Api.listModels()])
      setDatasets(dsRes.datasets)
      setModels(mdlRes.models)
      if (!selectedId && dsRes.datasets.length > 0) {
        setSelectedId(dsRes.datasets[0].id)
      }
    } catch (err) {
      message.error(String(err))
    }
  }

  useEffect(() => {
    void refresh()
    const unsub = subscribeJobs((job) => {
      if (job.job_type === 'dataset_qc' || job.job_type === 'rvc_train') {
        setActiveJob(job)
        if (job.status === 'succeeded' || job.status === 'failed') {
          void refresh()
        }
      }
    })
    return unsub
  }, [])

  const selected = datasets.find((d) => d.id === selectedId) ?? null

  const handleCreateDataset = async () => {
    if (!newName.trim()) {
      message.warning('请输入歌手数据集名称')
      return
    }
    try {
      const res = await v2Api.createDataset(newName.trim())
      setNewName('')
      setSelectedId(res.dataset.id)
      message.success('数据集创建成功')
      void refresh()
    } catch (err) {
      message.error(String(err))
    }
  }

  const handleRunQC = async () => {
    if (!selected) return
    try {
      const res = await v2Api.runDatasetQC(selected.id, unlockSpeechCap)
      setActiveJob(res.job)
      message.info('已派发干声体检与 80/20 切片任务')
    } catch (err) {
      message.error(String(err))
    }
  }

  const handleStartTrain = async () => {
    if (!selected) return
    try {
      const res = await v2Api.trainDataset(selected.id, {
        model_name: `${selected.name}_${sampleRate / 1000}k`,
        epochs,
        sample_rate: sampleRate,
      })
      setActiveJob(res.job)
      message.info('已派发 RVC v2 (48k + RMVPE + FAISS) 一键训练任务')
    } catch (err) {
      message.error(String(err))
    }
  }

  const profileMidi = (selected?.qc_report as { model_profile?: { midi_percentiles?: Record<string, number> } })
    ?.model_profile?.midi_percentiles

  return (
    <Space direction="vertical" size={16} style={{ width: '100%' }}>
      <Card title="1. 干声分档上传与 80/20 黄金配比体检">
        <Space wrap style={{ marginBottom: 16 }}>
          <Input
            placeholder="新建歌手数据集名称（如：林夕_干声）"
            value={newName}
            onChange={(e) => setNewName(e.target.value)}
            style={{ width: 260 }}
          />
          <Button type="primary" onClick={() => void handleCreateDataset()}>
            新建数据集
          </Button>
          <Select
            style={{ width: 240 }}
            placeholder="选择当前数据集"
            value={selectedId || undefined}
            onChange={setSelectedId}
            options={datasets.map((d) => ({ value: d.id, label: `${d.name} (${d.files.length} 个文件)` }))}
          />
        </Space>

        {selected && (
          <>
            <Divider style={{ margin: '12px 0' }} />
            <Row gutter={16} align="middle">
              <Col span={14}>
                <Space wrap>
                  <Typography.Text strong>上传分档：</Typography.Text>
                  <Select
                    style={{ width: 220 }}
                    value={uploadTag}
                    onChange={setUploadTag}
                    options={TAG_OPTIONS.map((o) => ({ value: o.value, label: o.label }))}
                  />
                  <Upload
                    multiple
                    showUploadList={false}
                    accept=".wav,.flac,.mp3,.m4a"
                    customRequest={async ({ file, onSuccess, onError }) => {
                      try {
                        await v2Api.uploadDatasetFile(selected.id, uploadTag, file as File)
                        message.success(`已上传 ${(file as File).name}`)
                        void refresh()
                        onSuccess?.({}, new XMLHttpRequest())
                      } catch (err) {
                        message.error(String(err))
                        onError?.(err as Error)
                      }
                    }}
                  >
                    <Button type="primary">上传音频到当前分档</Button>
                  </Upload>
                </Space>
              </Col>
              <Col span={10} style={{ textAlign: 'right' }}>
                <Space>
                  <Typography.Text type="secondary">解锁朗读 20% 上限</Typography.Text>
                  <Switch checked={unlockSpeechCap} onChange={setUnlockSpeechCap} />
                  <Button type="primary" onClick={() => void handleRunQC()}>
                    运行体检切片 & 音域建档
                  </Button>
                </Space>
              </Col>
            </Row>

            <Table
              style={{ marginTop: 12 }}
              size="small"
              rowKey={(r) => `${r.tag}_${r.filename}_${r.path}`}
              dataSource={selected.files}
              pagination={false}
              columns={[
                { title: '文件名', dataIndex: 'filename' },
                {
                  title: '分类标签',
                  dataIndex: 'tag',
                  render: (tag: string) => {
                    const opt = TAG_OPTIONS.find((o) => o.value === tag)
                    return <Tag color={opt?.color || 'default'}>{opt?.label || tag}</Tag>
                  },
                },
                {
                  title: '大小',
                  dataIndex: 'size_bytes',
                  render: (b: number) => `${(b / (1024 * 1024)).toFixed(2)} MB`,
                },
              ]}
            />

            {selected.total_song_sec > 0 && (
              <Alert
                style={{ marginTop: 12 }}
                type="success"
                showIcon
                message={`体检完成：歌唱 ${selected.total_song_sec.toFixed(1)}s + 朗读 ${selected.total_speech_sec.toFixed(1)}s（朗读占比 ${(selected.speech_ratio * 100).toFixed(1)}%）`}
                description={
                  profileMidi
                    ? `歌手舒适音域档案 (MIDI): p05=${profileMidi.p05} | p15=${profileMidi.p15} | 中位 p50=${profileMidi.p50} | p85=${profileMidi.p85} | p95=${profileMidi.p95}`
                    : '已完成 48kHz -18 LUFS 归一化与 80ms 呼吸保护切片。'
                }
              />
            )}

            <Divider style={{ margin: '16px 0' }} />
            <Space wrap>
              <Typography.Text strong>RVC v2 训练规格：</Typography.Text>
              <Select
                value={sampleRate}
                onChange={setSampleRate}
                style={{ width: 140 }}
                options={[
                  { value: 48000, label: '48k (推荐)' },
                  { value: 40000, label: '40k' },
                ]}
              />
              <Typography.Text>Epochs:</Typography.Text>
              <InputNumber min={25} max={1000} step={25} value={epochs} onChange={(v) => setEpochs(v ?? 250)} />
              <Button type="primary" size="large" onClick={() => void handleStartTrain()}>
                一键训练 RVC v2 (48k + RMVPE + FAISS)
              </Button>
            </Space>
          </>
        )}

        {activeJob && (
          <Card size="small" style={{ marginTop: 16 }} title={`实时任务进度：${activeJob.job_type} (${activeJob.status})`}>
            <Progress
              percent={Math.round(activeJob.progress)}
              status={activeJob.status === 'failed' ? 'exception' : activeJob.status === 'succeeded' ? 'success' : 'active'}
            />
            {activeJob.error && <Alert type="error" message={activeJob.error} style={{ marginTop: 8 }} />}
            <div style={{ maxHeight: 140, overflowY: 'auto', fontFamily: 'monospace', fontSize: 12, marginTop: 8 }}>
              {activeJob.logs.slice(-15).map((l, idx) => (
                <div key={idx}>
                  [{l.level}] {l.message}
                </div>
              ))}
            </div>
          </Card>
        )}
      </Card>

      <Card title="2. 已训练 / 已导入声学模型库">
        <Table
          size="small"
          rowKey="id"
          dataSource={models}
          pagination={false}
          columns={[
            {
              title: '模型名',
              dataIndex: 'name',
              render: (n: string, r: ModelRecord) => (
                <Space>
                  <Typography.Text strong>{n}</Typography.Text>
                  {r.is_default && <Tag color="green">默认</Tag>}
                </Space>
              ),
            },
            { title: '采样率', dataIndex: 'sample_rate', render: (sr: number) => `${sr / 1000}k` },
            { title: '状态', dataIndex: 'status', render: (s: string) => <Tag>{s}</Tag> },
            {
              title: '音域中位 (MIDI)',
              render: (_: unknown, r: ModelRecord) =>
                r.profile?.midi_percentiles?.p50
                  ? `${r.profile.midi_percentiles.p05} ~ ${r.profile.midi_percentiles.p95} (中位 ${r.profile.midi_percentiles.p50})`
                  : '未建档',
            },
            {
              title: '操作',
              render: (_: unknown, r: ModelRecord) =>
                !r.is_default && (
                  <Button
                    size="small"
                    onClick={async () => {
                      await v2Api.setDefaultModel(r.id)
                      message.success('已设为默认模型')
                      void refresh()
                    }}
                  >
                    设为默认
                  </Button>
                ),
            },
          ]}
        />
      </Card>
    </Space>
  )
}
