import {
  Alert,
  Button,
  Card,
  Form,
  Input,
  InputNumber,
  Modal,
  Select,
  Space,
  Switch,
  Table,
  Tag,
  Typography,
  message,
} from 'antd'
import { useEffect, useState } from 'react'
import { type ComputeNode, v2Api } from '../api/v2'

export function ComputeNodes() {
  const [nodes, setNodes] = useState<ComputeNode[]>([])
  const [loading, setLoading] = useState(false)
  const [healthMap, setHealthMap] = useState<Record<string, Record<string, unknown>>>({})
  const [modalOpen, setModalOpen] = useState(false)
  const [nodeType, setNodeType] = useState<'local' | 'colab_drive' | 'autodl_ssh'>('colab_drive')
  const [form] = Form.useForm()

  const refresh = async () => {
    setLoading(true)
    try {
      const res = await v2Api.listNodes()
      setNodes(res.nodes)
    } catch (err) {
      message.error(String(err))
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    void refresh()
  }, [])

  const handleActivate = async (id: string) => {
    try {
      await v2Api.activateNode(id)
      message.success('已切换当前算力节点')
      void refresh()
    } catch (err) {
      message.error(String(err))
    }
  }

  const handleCheckHealth = async (id: string) => {
    try {
      const res = await v2Api.checkNodeHealth(id)
      setHealthMap((prev) => ({ ...prev, [id]: res }))
      if (res.ok) {
        message.success('节点连通正常')
      } else {
        message.warning(`节点检测未通过: ${String(res.error ?? '未知错误')}`)
      }
    } catch (err) {
      message.error(String(err))
    }
  }

  const handleDelete = async (id: string) => {
    try {
      await v2Api.deleteNode(id)
      message.success('节点已删除')
      void refresh()
    } catch (err) {
      message.error(String(err))
    }
  }

  const handleCreate = async () => {
    const vals = await form.validateFields()
    const cfg: Record<string, unknown> = {}
    if (vals.node_type === 'colab_drive') {
      cfg.drive_root = vals.drive_root
      cfg.poll_interval_sec = vals.poll_interval_sec ?? 2.0
    } else if (vals.node_type === 'autodl_ssh') {
      cfg.host = vals.host
      cfg.port = vals.port ?? 22
      cfg.username = vals.username || 'root'
      cfg.password = vals.password || ''
      cfg.key_path = vals.key_path || ''
      cfg.remote_worker_port = vals.remote_worker_port ?? 18860
      cfg.auto_shutdown = Boolean(vals.auto_shutdown)
    } else {
      cfg.python_executable = vals.python_executable || ''
      cfg.device = vals.device || 'auto'
    }

    try {
      await v2Api.upsertNode({
        name: vals.name,
        node_type: vals.node_type,
        config: cfg,
        is_active: Boolean(vals.is_active),
      })
      message.success('算力节点已保存')
      setModalOpen(false)
      form.resetFields()
      void refresh()
    } catch (err) {
      message.error(String(err))
    }
  }

  return (
    <Space direction="vertical" size={16} style={{ width: '100%' }}>
      <Card
        title="算力节点管理（Local RTX 2060S / Colab L4 Drive / AutoDL SSH）"
        extra={
          <Space>
            <Button onClick={() => void refresh()}>刷新</Button>
            <Button type="primary" onClick={() => setModalOpen(true)}>
              新增云端/本地节点
            </Button>
          </Space>
        }
      >
        <Alert
          type="info"
          showIcon
          style={{ marginBottom: 16 }}
          message="Google Colab L4 合规说明"
          description="Colab 节点采用官方 Google Drive 挂载投递箱（jobs_inbox / jobs_outbox + models_cache），无需且严禁任何内网穿透工具。打开仓库中的 notebooks/VCA_Colab_Worker.ipynb 一键运行即可自动接单。"
        />

        <Table
          rowKey="id"
          loading={loading}
          dataSource={nodes}
          pagination={false}
          columns={[
            {
              title: '节点名称',
              dataIndex: 'name',
              render: (name: string, rec: ComputeNode) => (
                <Space>
                  <Typography.Text strong>{name}</Typography.Text>
                  {rec.is_active && <Tag color="green">当前激活</Tag>}
                </Space>
              ),
            },
            {
              title: '类型',
              dataIndex: 'node_type',
              render: (t: string) => {
                const map: Record<string, [string, string]> = {
                  local: ['blue', '本地子进程'],
                  colab_drive: ['gold', 'Colab Drive 投递箱'],
                  autodl_ssh: ['purple', 'AutoDL SSH 隧道'],
                }
                const [color, label] = map[t] ?? ['default', t]
                return <Tag color={color}>{label}</Tag>
              },
            },
            {
              title: '配置摘要',
              dataIndex: 'config',
              render: (cfg: Record<string, unknown>, rec: ComputeNode) => {
                if (rec.node_type === 'colab_drive') return String(cfg.drive_root || '未配置 Drive 路径')
                if (rec.node_type === 'autodl_ssh') {
                  return `${String(cfg.username || 'root')}@${String(cfg.host || '')}:${String(cfg.port || 22)} ${
                    cfg.auto_shutdown ? '(跑完自动关机)' : ''
                  }`
                }
                return `device=${String(cfg.device || 'auto')}`
              },
            },
            {
              title: '连通检测',
              render: (_: unknown, rec: ComputeNode) => {
                const h = healthMap[rec.id]
                if (!h) return <Typography.Text type="secondary">未检测</Typography.Text>
                return h.ok ? (
                  <Tag color="success">
                    在线 {h.vram_gb ? `(${String(h.vram_gb)}GB VRAM)` : ''}
                  </Tag>
                ) : (
                  <Tag color="error">{String(h.error || '离线')}</Tag>
                )
              },
            },
            {
              title: '操作',
              render: (_: unknown, rec: ComputeNode) => (
                <Space>
                  {!rec.is_active && (
                    <Button size="small" type="primary" onClick={() => void handleActivate(rec.id)}>
                      设为当前
                    </Button>
                  )}
                  <Button size="small" onClick={() => void handleCheckHealth(rec.id)}>
                    检测连通
                  </Button>
                  {rec.id !== 'node_local' && (
                    <Button size="small" danger onClick={() => void handleDelete(rec.id)}>
                      删除
                    </Button>
                  )}
                </Space>
              ),
            },
          ]}
        />
      </Card>

      <Modal
        title="配置算力节点"
        open={modalOpen}
        onOk={() => void handleCreate()}
        onCancel={() => setModalOpen(false)}
        okText="保存节点"
      >
        <Form
          form={form}
          layout="vertical"
          initialValues={{ node_type: 'colab_drive', port: 22, username: 'root', remote_worker_port: 18860, is_active: true }}
        >
          <Form.Item name="name" label="节点名称" rules={[{ required: true, message: '请输入节点名称' }]}>
            <Input placeholder="例如：Colab L4 24GB 或 AutoDL 4090" />
          </Form.Item>
          <Form.Item name="node_type" label="算力后端类型" rules={[{ required: true }]}>
            <Select
              onChange={(v) => setNodeType(v)}
              options={[
                { value: 'colab_drive', label: 'Google Colab L4（Drive 投递箱）' },
                { value: 'autodl_ssh', label: 'AutoDL 4090（SSH 隧道 + SFTP）' },
                { value: 'local', label: '本地 GPU / CPU（Windows 2060S / Mac）' },
              ]}
            />
          </Form.Item>

          {nodeType === 'colab_drive' && (
            <Form.Item
              name="drive_root"
              label="本地 Google Drive 同步目录"
              rules={[{ required: true, message: '请输入 Drive 本地同步目录' }]}
            >
              <Input placeholder="/Users/you/Library/CloudStorage/GoogleDrive-.../My Drive/VCA-Studio" />
            </Form.Item>
          )}

          {nodeType === 'autodl_ssh' && (
            <>
              <Form.Item name="host" label="SSH 主机" rules={[{ required: true }]}>
                <Input placeholder="connect.westb.seetacloud.com" />
              </Form.Item>
              <Space style={{ width: '100%' }}>
                <Form.Item name="port" label="SSH 端口">
                  <InputNumber min={1} max={65535} />
                </Form.Item>
                <Form.Item name="username" label="用户名">
                  <Input />
                </Form.Item>
                <Form.Item name="remote_worker_port" label="远端 Worker 端口">
                  <InputNumber min={1024} max={65535} />
                </Form.Item>
              </Space>
              <Form.Item name="password" label="SSH 密码（可选，与密钥二选一）">
                <Input.Password />
              </Form.Item>
              <Form.Item name="key_path" label="SSH 私钥路径（可选）">
                <Input placeholder="~/.ssh/id_rsa" />
              </Form.Item>
              <Form.Item name="auto_shutdown" label="队列清空后自动关机省费" valuePropName="checked">
                <Switch />
              </Form.Item>
            </>
          )}

          {nodeType === 'local' && (
            <Form.Item name="python_executable" label="Python 解释器路径（留空默认当前环境）">
              <Input placeholder="留空自动使用当前 venv Python" />
            </Form.Item>
          )}

          <Form.Item name="is_active" label="保存后立即激活" valuePropName="checked">
            <Switch />
          </Form.Item>
        </Form>
      </Modal>
    </Space>
  )
}
