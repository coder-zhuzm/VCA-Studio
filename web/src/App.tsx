import { Badge, Button, Drawer, Layout, Menu, Progress, Space, Tag, Typography, message } from 'antd'
import { useEffect, useRef, useState } from 'react'
import { Link, Navigate, Route, Routes, useLocation } from 'react-router-dom'
import { type ComputeNode, type JobRecord, subscribeJobs, v2Api } from './api/v2'
import { ComputeNodes } from './pages/ComputeNodes'
import { DatasetTrain } from './pages/DatasetTrain'
import { Workbench } from './pages/Workbench'
import { V3Layout } from './v3/V3Layout'
import { V3Home } from './v3/pages/V3Home'
import { V3Queue } from './v3/pages/V3Queue'
import { V3Review } from './v3/pages/V3Review'

const V2_PATHS = ['/workbench', '/train', '/nodes']

const NAV_ITEMS = [
  { key: '/', label: <Link to="/">← 返回 V3 翻唱首页</Link> },
  { key: '/workbench', label: <Link to="/workbench">V2 翻唱与改词工作台</Link> },
  { key: '/train', label: <Link to="/train">歌手模型库与训练</Link> },
  { key: '/nodes', label: <Link to="/nodes">算力节点配置</Link> },
]

const PAGE_TITLES: Record<string, { title: string; subtitle: string }> = {
  '/workbench': {
    title: 'AI 翻唱与改词工作台 (V2)',
    subtitle: '48kHz 三段分离 · 智能定调 · 免乐理增减字改词 · 棚级母带混音',
  },
  '/train': {
    title: '歌手模型库与 48k 训练中心',
    subtitle: '干声 80/20 黄金配比体检 · RMVPE 音域建档 · RVC v2 + FAISS 768 维训练',
  },
  '/nodes': {
    title: '混合算力节点调度',
    subtitle: '本机 RTX 2060S · Google Colab L4 投递箱 · AutoDL SSH 隧道',
  },
}

const JOB_LABELS: Record<string, string> = {
  separate: '三段高保真分离',
  dataset_qc: '干声 80/20 体检',
  rvc_train: 'RVC v2 (48k) 训练',
  rvc_infer: 'RVC v2 (48k) 换声',
  transcribe_score: '原曲扒谱与调式识别',
  svs_render: '改词乐句增量渲染',
  auto_mix: '棚级自动混音母带',
}

export function App() {
  const location = useLocation()
  const isV2Route = V2_PATHS.some((p) => location.pathname === p || location.pathname.startsWith(`${p}/`))

  if (!isV2Route) {
    return (
      <V3Layout>
        <Routes>
          <Route path="/" element={<V3Home />} />
          <Route path="/queue" element={<V3Queue />} />
          <Route path="/review" element={<V3Review />} />
          <Route path="/review/:coverId" element={<V3Review />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </V3Layout>
    )
  }

  return <V2Shell />
}

function V2Shell() {
  const location = useLocation()
  const [activeNode, setActiveNode] = useState<ComputeNode | null>(null)
  const [recentJobs, setRecentJobs] = useState<JobRecord[]>([])
  const [drawerOpen, setDrawerOpen] = useState(false)
  const logBoxRef = useRef<HTMLDivElement | null>(null)
  const autoScrollRef = useRef(true)

  const scrollLogsToBottom = () => {
    const el = logBoxRef.current
    if (el) {
      el.scrollTop = el.scrollHeight
    }
  }

  useEffect(() => {
    v2Api
      .health()
      .then((res) => setActiveNode(res.active_node))
      .catch(() => setActiveNode(null))
    v2Api
      .listJobs()
      .then((res) => setRecentJobs(res.jobs.slice(0, 15)))
      .catch(() => {})
  }, [location.pathname])

  useEffect(() => {
    const unsub = subscribeJobs((job) => {
      setRecentJobs((prev) => {
        const rest = prev.filter((j) => j.id !== job.id)
        return [job, ...rest].slice(0, 20)
      })
    })
    return unsub
  }, [])

  const [selectedJobId, setSelectedJobId] = useState<string | null>(null)
  const runningJob = recentJobs.find((j) => j.status === 'running' || j.status === 'pending') ?? null
  const latestJob =
    (selectedJobId ? recentJobs.find((j) => j.id === selectedJobId) : null) ?? runningJob ?? recentJobs[0] ?? null
  const latestLogCount = latestJob?.logs?.length ?? 0
  const meta = PAGE_TITLES[location.pathname] ?? PAGE_TITLES['/workbench']

  useEffect(() => {
    if (drawerOpen) {
      autoScrollRef.current = true
      const t = window.setTimeout(scrollLogsToBottom, 50)
      return () => window.clearTimeout(t)
    }
  }, [drawerOpen])

  useEffect(() => {
    if (drawerOpen && autoScrollRef.current) {
      requestAnimationFrame(scrollLogsToBottom)
    }
  }, [drawerOpen, latestJob?.id, latestLogCount])

  const handleCancelJob = async (jobId: string) => {
    try {
      await v2Api.cancelJob(jobId)
      message.warning('已发送取消指令')
    } catch (err) {
      message.error(String(err))
    }
  }

  return (
    <Layout style={{ minHeight: '100vh', background: '#0b0f17' }}>
      <Layout.Sider
        width={224}
        style={{
          borderRight: '1px solid #1f2a3d',
          display: 'flex',
          flexDirection: 'column',
        }}
      >
        <div style={{ padding: '20px 18px 14px', borderBottom: '1px solid #1a2333' }}>
          <Space align="center" size={10}>
            <div
              style={{
                width: 30,
                height: 30,
                borderRadius: 8,
                background: 'linear-gradient(135deg, #10b981 0%, #22d3ee 100%)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                fontWeight: 800,
                color: '#06121a',
                fontSize: 14,
              }}
            >
              V2
            </div>
            <div>
              <Typography.Text strong style={{ fontSize: 15, display: 'block', lineHeight: 1.2 }}>
                VCA-Studio
              </Typography.Text>
              <Typography.Text style={{ fontSize: 11, color: '#64748b' }}>
                48kHz AI Vocal DAW
              </Typography.Text>
            </div>
          </Space>
        </div>

        <Menu
          theme="dark"
          mode="inline"
          selectedKeys={[location.pathname]}
          items={NAV_ITEMS}
          style={{ borderRight: 0, padding: '10px 8px' }}
        />

        <div
          style={{
            position: 'absolute',
            bottom: 0,
            left: 0,
            right: 0,
            padding: '12px 14px',
            borderTop: '1px solid #1a2333',
            background: '#0a0f1a',
          }}
        >
          <Space direction="vertical" size={4} style={{ width: '100%' }}>
            <Space style={{ justifyContent: 'space-between', width: '100%' }}>
              <Typography.Text style={{ fontSize: 11, color: '#64748b' }}>当前算力节点</Typography.Text>
              <Badge status={activeNode ? 'processing' : 'error'} />
            </Space>
            <Typography.Text ellipsis style={{ fontSize: 12, color: activeNode ? '#34d399' : '#f87171' }}>
              {activeNode ? activeNode.name : '后端未连接'}
            </Typography.Text>
          </Space>
        </div>
      </Layout.Sider>

      <Layout style={{ background: '#0b0f17' }}>
        <Layout.Header
          style={{
            height: 58,
            lineHeight: 'normal',
            padding: '0 24px',
            borderBottom: '1px solid #1f2a3d',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
          }}
        >
          <div>
            <Typography.Text strong style={{ fontSize: 16, display: 'block', lineHeight: 1.25 }}>
              {meta.title}
            </Typography.Text>
            <Typography.Text style={{ fontSize: 12, color: '#64748b' }}>{meta.subtitle}</Typography.Text>
          </div>

          <Space size={12}>
            <Link to="/">
              <Button size="small" type="primary" ghost>
                切回 V3 首页
              </Button>
            </Link>
            {runningJob && (
              <Space
                size={10}
                style={{
                  background: 'rgba(16, 185, 129, 0.1)',
                  border: '1px solid rgba(16, 185, 129, 0.35)',
                  borderRadius: 999,
                  padding: '4px 12px',
                  cursor: 'pointer',
                }}
                onClick={() => setDrawerOpen(true)}
              >
                <Badge status="processing" />
                <Typography.Text style={{ fontSize: 12, color: '#34d399' }}>
                  {JOB_LABELS[runningJob.job_type] ?? runningJob.job_type} · {Math.round(runningJob.progress)}%
                </Typography.Text>
              </Space>
            )}
            <Button size="small" onClick={() => setDrawerOpen(true)}>
              任务与实时日志 ({recentJobs.length})
            </Button>
          </Space>
        </Layout.Header>

        <Layout.Content style={{ padding: '18px 24px 28px', overflowY: 'auto' }}>
          <Routes>
            <Route path="/workbench" element={<Workbench />} />
            <Route path="/train" element={<DatasetTrain />} />
            <Route path="/nodes" element={<ComputeNodes />} />
            <Route path="*" element={<Navigate to="/workbench" replace />} />
          </Routes>
        </Layout.Content>
      </Layout>

      <Drawer
        title="算力任务队列与实时日志"
        open={drawerOpen}
        onClose={() => setDrawerOpen(false)}
        width={560}
      >
        <Space direction="vertical" size={14} style={{ width: '100%' }}>
          {latestJob && (
            <div className="studio-panel" style={{ padding: 14 }}>
              <Space style={{ width: '100%', justifyContent: 'space-between', marginBottom: 8 }}>
                <Space>
                  <Typography.Text strong>
                    {JOB_LABELS[latestJob.job_type] ?? latestJob.job_type}
                  </Typography.Text>
                  <Tag
                    color={
                      latestJob.status === 'succeeded'
                        ? 'green'
                        : latestJob.status === 'failed'
                          ? 'red'
                          : latestJob.status === 'cancelled'
                            ? 'default'
                            : 'processing'
                    }
                  >
                    {latestJob.status} · {latestJob.stage}
                  </Tag>
                </Space>
                {(latestJob.status === 'running' || latestJob.status === 'pending') && (
                  <Button size="small" danger onClick={() => void handleCancelJob(latestJob.id)}>
                    取消任务
                  </Button>
                )}
              </Space>
              <Progress
                percent={Math.round(latestJob.progress)}
                size="small"
                status={
                  latestJob.status === 'failed'
                    ? 'exception'
                    : latestJob.status === 'succeeded'
                      ? 'success'
                      : 'active'
                }
              />
              {latestJob.error && (
                <Typography.Text type="danger" style={{ fontSize: 12, display: 'block', marginTop: 6 }}>
                  {latestJob.error}
                </Typography.Text>
              )}
              <div
                ref={logBoxRef}
                className="studio-log-box"
                style={{ marginTop: 10 }}
                onScroll={(e) => {
                  const el = e.currentTarget
                  autoScrollRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 36
                }}
              >
                {(latestJob.logs || []).length === 0 ? (
                  <span style={{ color: '#64748b' }}>等待日志输出...</span>
                ) : (
                  latestJob.logs.slice(-80).map((lg, i) => (
                    <div key={i} style={{ color: lg.level === 'error' ? '#f87171' : '#cbd5e1' }}>
                      [{lg.ts?.slice(11, 19) || '--:--:--'}] {lg.message}
                    </div>
                  ))
                )}
              </div>
            </div>
          )}

          <Typography.Text type="secondary" style={{ fontSize: 12 }}>
            最近任务记录（点击可查看该任务日志）
          </Typography.Text>
          {recentJobs.map((j) => {
            const isSelected = latestJob?.id === j.id
            return (
              <div
                key={j.id}
                onClick={() => {
                  setSelectedJobId(j.id)
                  autoScrollRef.current = true
                }}
                style={{
                  padding: '8px 12px',
                  borderRadius: 8,
                  border: isSelected ? '1px solid #10b981' : '1px solid #1f2a3d',
                  background: isSelected ? '#102032' : '#0e1525',
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  cursor: 'pointer',
                }}
              >
                <div>
                  <Typography.Text style={{ fontSize: 13 }}>
                    {JOB_LABELS[j.job_type] ?? j.job_type}
                  </Typography.Text>
                  <Typography.Text style={{ fontSize: 11, color: '#64748b', display: 'block' }}>
                    {j.stage} · {Math.round(j.progress)}%
                  </Typography.Text>
                </div>
                <Tag
                  color={
                    j.status === 'succeeded'
                      ? 'green'
                      : j.status === 'failed'
                        ? 'red'
                        : j.status === 'cancelled'
                          ? 'default'
                          : 'processing'
                  }
                >
                  {j.status}
                </Tag>
              </div>
            )
          })}
        </Space>
      </Drawer>
    </Layout>
  )
}
