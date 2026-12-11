import { ReactNode, useState } from 'react'
import { useLocation, Outlet } from 'react-router-dom'
import { LayoutDashboard, Image, Video, Settings, GalleryVerticalEnd, Zap, FlaskConical, Layers, Sparkles, Cpu, HardDrive } from 'lucide-react'
import { clsx } from 'clsx'
import Sidebar from './Sidebar'

interface LayoutProps {
  children?: ReactNode
}

const navigation = [
  { path: '/', label: 'דשבורד', icon: LayoutDashboard },
  { path: '/text-to-image', label: 'טקסט לתמונה', icon: Image },
  { path: '/img2img', label: 'תמונה לתמונה (Img2Img)', icon: Layers },
  { path: '/smart-ai-edit', label: 'עריכת AI חכמה', icon: Sparkles },
  { path: '/upscale-restore', label: 'הגדלה ושחזור', icon: Zap },
  { path: '/edit-image', label: 'עריכת תמונה', icon: FlaskConical },
  { path: '/text-to-video', label: 'טקסט לוידאו', icon: Video },
  { path: '/image-to-video', label: 'תמונה לוידאו', icon: GalleryVerticalEnd },
  { path: '/stress-test', label: 'בדיקת 5 דקות', icon: Cpu },
  { path: '/gallery', label: 'גלריה', icon: HardDrive },
  { path: '/settings', label: 'הגדרות', icon: Settings },
] as const

export default function Layout({ children }: LayoutProps) {
  const location = useLocation()
  const [sidebarOpen, setSidebarOpen] = useState(true)

  return (
    <div className="flex h-screen overflow-hidden" dir="rtl">
      <Sidebar
        navigation={navigation}
        activePath={location.pathname}
        isOpen={sidebarOpen}
        onToggle={() => setSidebarOpen(!sidebarOpen)}
      />
      <div className={clsx('flex-1 flex flex-col overflow-hidden transition-all duration-300', sidebarOpen ? 'lg:pl-64' : 'lg:pl-20')}>
        <header className={clsx('flex items-center justify-between px-4 py-3 bg-white border-b border-surface-200 transition-all duration-300', sidebarOpen ? 'lg:pl-0' : 'lg:pl-44')}>
          <button
            onClick={() => setSidebarOpen(!sidebarOpen)}
            className="lg:hidden btn-ghost p-2"
            aria-label={sidebarOpen ? 'סגור סרגל צד' : 'פתח סרגל צד'}
          >
            <svg className="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d={sidebarOpen ? "M6 18L18 6M6 6l12 12" : "M4 6h16M4 12h16M4 18h16"} />
            </svg>
          </button>
          <h1 className="text-xl font-bold text-surface-900 flex-1 text-center lg:text-right">
            NIZARAI
          </h1>
          <div className="flex items-center gap-4">
            <span className="text-sm text-surface-500 hidden sm:block">סטודיו מקומי ל-AI</span>
          </div>
        </header>
        <main className="flex-1 overflow-y-auto p-4 lg:p-6">
          {children ?? <Outlet />}
        </main>
      </div>
    </div>
  )
}