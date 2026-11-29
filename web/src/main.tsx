import 'antd/dist/reset.css'
import './styles/studio.css'

import { ConfigProvider, theme } from 'antd'
import React from 'react'
import ReactDOM from 'react-dom/client'
import { HashRouter } from 'react-router-dom'
import { App } from './App'

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <ConfigProvider
      theme={{
        algorithm: theme.darkAlgorithm,
        token: {
          colorPrimary: '#10b981',
          colorInfo: '#22d3ee',
          colorBgBase: '#0b0f17',
          colorBgContainer: '#111827',
          colorBgElevated: '#161f30',
          colorBorder: '#1f2a3d',
          borderRadius: 10,
          fontFamily: "'Inter', 'PingFang SC', 'Microsoft YaHei', system-ui, sans-serif",
        },
        components: {
          Layout: {
            bodyBg: '#0b0f17',
            siderBg: '#0d1320',
            headerBg: '#0d1320',
          },
          Menu: {
            darkItemBg: '#0d1320',
            darkItemSelectedBg: 'rgba(16, 185, 129, 0.16)',
            darkItemSelectedColor: '#34d399',
          },
        },
      }}
    >
      <HashRouter>
        <App />
      </HashRouter>
    </ConfigProvider>
  </React.StrictMode>,
)
