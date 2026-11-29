import { Layout, Menu, Tag, Typography } from 'antd'
import { useEffect, useState } from 'react'
import { Link, Navigate, Route, Routes, useLocation } from 'react-router-dom'
import { type ComputeNode, v2Api } from './api/v2'
import { ComputeNodes } from './pages/ComputeNodes'
import { DatasetTrain } from './pages/DatasetTrain'
import { Workbench } from './pages/Workbench'

const items = [
  { key: '/workbench', label: <Link to="/workbench">改高改词工作台</Link> },
  { key: '/train', label: <Link to="/train">干声体检与训练</Link> },
  { key: '/nodes', label: <Link to="/nodes">算力节点配置</Link> },
]

export function App() {
  const location = useLocation()
  const [activeNode, setActiveNode] = useState<ComputeNode | null>(null)

  useEffect(() => {
    v2Api
      .health()
      .then((res) => setActiveNode(res.active_node))
      .catch(() => setActiveNode(null))
  }, [location.pathname])

  return (
    <Layout style={{ minHeight: '100vh' }}>
      <Layout.Sider width={210} theme="dark">
        <Typography.Title level={4} style={{ color: 'white', padding: '18px 18px 6px', margin: 0 }}>
          VCA-Studio V2
        </Typography.Title>
        <div style={{ padding: '0 18px 14px' }}>
          <Tag color={activeNode ? 'green' : 'red'}>
            {activeNode ? `算力: ${activeNode.name}` : '后端未连接'}
          </Tag>
        </div>
        <Menu
          theme="dark"
          mode="inline"
          selectedKeys={[location.pathname]}
          items={items}
        />
      </Layout.Sider>
      <Layout>
        <Layout.Content style={{ padding: 20 }}>
          <Routes>
            <Route path="/workbench" element={<Workbench />} />
            <Route path="/train" element={<DatasetTrain />} />
            <Route path="/nodes" element={<ComputeNodes />} />
            <Route path="*" element={<Navigate to="/workbench" replace />} />
          </Routes>
        </Layout.Content>
      </Layout>
    </Layout>
  )
}
