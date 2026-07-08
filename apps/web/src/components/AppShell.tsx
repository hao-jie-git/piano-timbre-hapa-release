import type { ReactNode } from 'react'

export type PageKey = 'home' | 'single' | 'score' | 'hapa' | 'batch' | 'history' | 'models'

const navItems: { key: PageKey; label: string }[] = [
  { key: 'home', label: '首页' },
  { key: 'single', label: '单音频分析' },
  { key: 'score', label: '评分解释' },
  { key: 'hapa', label: 'HAPA 高级分析' },
  { key: 'batch', label: '批量分析' },
  { key: 'history', label: '历史报告' },
  { key: 'models', label: '模型状态' },
]

export function AppShell({
  activePage,
  onNavigate,
  children,
}: {
  activePage: PageKey
  onNavigate: (page: PageKey) => void
  children: ReactNode
}) {
  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">P</div>
          <div>
            <strong>钢琴音色分析</strong>
            <span>识别 评分 解释 报告</span>
          </div>
        </div>
        <nav>
          {navItems.map((item) => (
            <button
              key={item.key}
              className={item.key === activePage ? 'nav-item active' : 'nav-item'}
              type="button"
              onClick={() => onNavigate(item.key)}
            >
              {item.label}
            </button>
          ))}
        </nav>
        <div className="sidebar-note">默认推荐模型来自后端注册表，HAPA 不默认宣称优于 ResNet。</div>
      </aside>
      <main className="main-content">{children}</main>
    </div>
  )
}
