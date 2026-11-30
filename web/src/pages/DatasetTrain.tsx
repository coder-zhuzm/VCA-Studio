import {
  Alert,
  Button,
  Card,
  Col,
  Divider,
  Input,
  InputNumber,
  Popconfirm,
  Progress,
  Row,
  Select,
  Space,
  Switch,
  Table,
  Tabs,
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

  // External model import form
  const [impName, setImpName] = useState('')
  const [impSr, setImpSr] = useState(48000)
  const [impPth, setImpPth] = useState<File | null>(null)
  const [impIdx, setImpIdx] = useState<File | null>(null)
  const [importing, setImporting] = useState(false)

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
    const res = await v2Api.createDataset(newName.trim())
    setNewName('')
    setSelectedId(res.dataset.id)
    message.success('数据集创建成功')
    void refresh()
  }

  const handleImportModel = async () => {
    if (!impName.trim() || !impPth) {
      message.warning('请填写模型名称并选择 .pth 权重文件')
      return
    }
    setImporting(true)
    try {
      await v2Api.importModelFiles(impName.trim(), impSr, impPth, impIdx)
      setImpName('')
      setImpPth(null)
      setImpIdx(null)
      message.success('外部 RVC 模型已导入模型库')
      await refresh()
    } catch (err) {
      message.error(String(err))
    } finally {
      setImporting(false)
    }
  }

  const profileMidi = (selected?.qc_report as { model_profile?: { midi_percentiles?: Record<string, number> } })
    ?.model_profile?.midi_percentiles

  return (
    <Tabs
      defaultActiveKey="models"
      items={[
        {
          key: 'models',
          label: `歌手模型库 (${models.length})`,
          children: (
            <Space direction="vertical" size={16} style={{ width: '100%' }}>
              <Card className="studio-panel" size="small" title="导入现成 RVC v2 歌手模型（.pth + .index）">
                <Row gutter={[12, 12]} align="middle">
                  <Col xs={24} md={6}>
                    <Input
                      placeholder="歌手模型名称（如：林俊杰_48k）"
                      value={impName}
                      onChange={(e) => setImpName(e.target.value)}
                    />
                  </Col>
                  <Col xs={12} md={4}>
                    <Select
                      style={{ width: '100%' }}
                      value={impSr}
                      onChange={setImpSr}
                      options={[
                        { value: 48000, label: '48kHz (推荐)' },
                        { value: 40000, label: '40kHz' },
                      ]}
                    />
                  </Col>
                  <Col xs={12} md={5}>
                    <Upload
                      beforeUpload={(f) => {
                        setImpPth(f)
                        if (!impName) setImpName(f.name.replace(/\.pth$/i, ''))
                        return false
                      }}
                      showUploadList={false}
                      accept=".pth"
                    >
                      <Button block>{impPth ? `✓ ${impPth.name}` : '选择 .pth 权重文件'}</Button>
                    </Upload>
                  </Col>
                  <Col xs={12} md={5}>
                    <Upload
                      beforeUpload={(f) => {
                        setImpIdx(f)
                        return false
                      }}
                      showUploadList={false}
                      accept=".index"
                    >
                      <Button block>{impIdx ? `✓ ${impIdx.name}` : '选择 .index 索引 (可选)'}</Button>
                    </Upload>
                  </Col>
                  <Col xs={12} md={4}>
                    <Button type="primary" block loading={importing} onClick={() => void handleImportModel()}>
                      导入模型库
                    </Button>
                  </Col>
                </Row>
              </Card>

              <Card className="studio-panel" size="small" title="已就绪的歌手声学模型">
                <Table
                  rowKey="id"
                  size="small"
                  pagination={false}
                  dataSource={models}
                  columns={[
                    {
                      title: '歌手模型',
                      dataIndex: 'name',
                      render: (name: string, rec: ModelRecord) => (
                        <Space>
                          <Typography.Text strong>{name}</Typography.Text>
                          {rec.is_default && <Tag color="green">默认</Tag>}
                        </Space>
                      ),
                    },
                    {
                      title: '规格',
                      render: (_, rec: ModelRecord) => (
                        <Space size={4}>
                          <Tag color="blue">{rec.sample_rate / 1000}kHz</Tag>
                          <Tag color={rec.index_path ? 'cyan' : 'default'}>
                            {rec.index_path ? 'FAISS 768维' : '无索引'}
                          </Tag>
                        </Space>
                      ),
                    },
                    {
                      title: '舒适音域 (MIDI)',
                      render: (_, rec: ModelRecord) => {
                        const mp = rec.profile?.midi_percentiles
                        if (!mp?.p15 || !mp?.p85) return <Typography.Text type="secondary">未建档</Typography.Text>
                        return (
                          <Typography.Text>
                            {mp.p15.toFixed(1)} ~ {mp.p85.toFixed(1)} (中位 {mp.p50?.toFixed(1)})
                          </Typography.Text>
                        )
                      },
                    },
                    {
                      title: '操作',
                      width: 180,
                      render: (_, rec: ModelRecord) => (
                        <Space>
                          {!rec.is_default && (
                            <Button
                              size="small"
                              onClick={async () => {
                                await v2Api.setDefaultModel(rec.id)
                                message.success('已设为默认歌手模型')
                                void refresh()
                              }}
                            >
                              设为默认
                            </Button>
                          )}
                          <Popconfirm
                            title={`永久删除歌手模型「${rec.name}」？`}
                            description="将同步物理删除模型库内的 .pth / .index 副本文件，此操作不可撤销。"
                            okText="确认永久删除"
                            cancelText="取消"
                            okButtonProps={{ danger: true }}
                            onConfirm={async () => {
                              await v2Api.deleteModel(rec.id)
                              message.success(`已永久删除模型：${rec.name}`)
                              void refresh()
                            }}
                          >
                            <Button size="small" danger type="text">
                              删除
                            </Button>
                          </Popconfirm>
                        </Space>
                      ),
                    },
                  ]}
                />
              </Card>
            </Space>
          ),
        },
        {
          key: 'train',
          label: '干声 80/20 体检与 48k 训练',
          children: (
            <Space direction="vertical" size={16} style={{ width: '100%' }}>
              <Card className="studio-panel" size="small" title="1. 选择或新建歌手干声数据集">
                <Space wrap>
                  <Select
                    style={{ width: 240 }}
                    placeholder="选择当前数据集"
                    value={selectedId || undefined}
                    onChange={setSelectedId}
                    options={datasets.map((d) => ({ value: d.id, label: `${d.name} (${d.files.length} 个文件)` }))}
                  />
                  <Input
                    placeholder="新建数据集名称（如：我的干声）"
                    value={newName}
                    onChange={(e) => setNewName(e.target.value)}
                    style={{ width: 220 }}
                  />
                  <Button type="primary" onClick={() => void handleCreateDataset()}>
                    新建数据集
                  </Button>
                </Space>

                {selected && (
                  <>
                    <Divider style={{ margin: '14px 0' }} />
                    <Row gutter={16} align="middle">
                      <Col xs={24} md={14}>
                        <Space wrap>
                          <Typography.Text strong>干声分档：</Typography.Text>
                          <Select
                            style={{ width: 230 }}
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
                                await refresh()
                                onSuccess?.({}, new XMLHttpRequest())
                              } catch (err) {
                                message.error(String(err))
                                onError?.(err as Error)
                              }
                            }}
                          >
                            <Button type="primary" ghost>
                              上传干声文件 (可多选)
                            </Button>
                          </Upload>
                        </Space>
                      </Col>
                      <Col xs={24} md={10} style={{ textAlign: 'right' }}>
                        <Space>
                          <Typography.Text type="secondary" style={{ fontSize: 12 }}>
                            解锁朗读 20% 上限
                          </Typography.Text>
                          <Switch size="small" checked={unlockSpeechCap} onChange={setUnlockSpeechCap} />
                          <Button
                            type="primary"
                            disabled={selected.files.length === 0}
                            onClick={async () => {
                              const res = await v2Api.runDatasetQC(selected.id, unlockSpeechCap)
                              setActiveJob(res.job)
                              message.info('已派发干声体检与 80/20 切片任务')
                            }}
                          >
                            一键体检建档
                          </Button>
                        </Space>
                      </Col>
                    </Row>

                    {selected.total_song_sec > 0 && (
                      <Alert
                        style={{ marginTop: 12 }}
                        type="success"
                        showIcon
                        message={`歌唱 ${selected.total_song_sec.toFixed(1)}s · 朗读 ${selected.total_speech_sec.toFixed(1)}s（朗读占比 ${(selected.speech_ratio * 100).toFixed(1)}%）`}
                        description={
                          profileMidi
                            ? `RMVPE 音域分位数 (MIDI)：p05=${profileMidi.p05} | p15=${profileMidi.p15} | p50=${profileMidi.p50} | p85=${profileMidi.p85} | p95=${profileMidi.p95}`
                            : undefined
                        }
                      />
                    )}
                  </>
                )}
              </Card>

              {selected && (
                <Card className="studio-panel" size="small" title="2. 启动 RVC v2 (48k + RMVPE + FAISS) 训练">
                  <Space wrap size={16} align="center">
                    <Space>
                      <Typography.Text>采样率：</Typography.Text>
                      <Select
                        value={sampleRate}
                        onChange={setSampleRate}
                        style={{ width: 130 }}
                        options={[
                          { value: 48000, label: '48kHz (推荐)' },
                          { value: 40000, label: '40kHz' },
                        ]}
                      />
                    </Space>
                    <Space>
                      <Typography.Text>训练轮数 (Epochs)：</Typography.Text>
                      <InputNumber min={10} max={1000} step={25} value={epochs} onChange={(v) => setEpochs(v ?? 250)} />
                    </Space>
                    <Button
                      type="primary"
                      size="large"
                      disabled={selected.status !== 'qc_ready' && selected.total_song_sec <= 0}
                      onClick={async () => {
                        const res = await v2Api.trainDataset(selected.id, {
                          model_name: `${selected.name}_${sampleRate / 1000}k`,
                          epochs,
                          sample_rate: sampleRate,
                        })
                        setActiveJob(res.job)
                        message.info('已派发 RVC v2 (48k) 训练任务（2060S 自动 batch=4, fp16=True）')
                      }}
                    >
                      开始 48k 模型训练
                    </Button>
                  </Space>

                  {activeJob && (
                    <div style={{ marginTop: 14 }}>
                      <Progress
                        percent={Math.round(activeJob.progress)}
                        status={
                          activeJob.status === 'failed'
                            ? 'exception'
                            : activeJob.status === 'succeeded'
                              ? 'success'
                              : 'active'
                        }
                      />
                      {activeJob.error && <Alert type="error" message={activeJob.error} style={{ marginTop: 8 }} />}
                    </div>
                  )}
                </Card>
              )}
            </Space>
          ),
        },
      ]}
    />
  )
}
