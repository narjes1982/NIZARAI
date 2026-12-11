import { Link, useLocation } from 'react-router-dom'
import { LucideIcon } from 'lucide-react'
import { clsx } from 'clsx'

interface NavItem {
  path: string
  label: string
  icon: LucideIcon
}

interface SidebarProps {
  navigation: readonly NavItem[]
  activePath: string
  isOpen: boolean
  onToggle: () => void
}

export default function Sidebar({ navigation, activePath, isOpen, onToggle }: SidebarProps) {
  void activePath;
  const location = useLocation()

  return (
    <aside
      className={clsx(
        'fixed lg:static inset-y-0 right-0 z-40 flex flex-col bg-white border-l border-surface-200 transition-all duration-300 ease-in-out',
        isOpen ? 'w-64' : 'w-20'
      )}
      dir="rtl"
    >
      <div className="flex items-center justify-between h-16 px-4 border-b border-surface-200">
        <span className={clsx('font-bold text-xl text-primary-700 transition-opacity duration-200', isOpen ? 'opacity-100' : 'opacity-0')}>
          NIZARAI
        </span>
        <button
          onClick={onToggle}
          className="lg:hidden btn-ghost p-1"
          aria-label={isOpen ? 'סגור סרגל צד' : 'פתח סרגל צד'}
        >
          <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
          </svg>
        </button>
      </div>

      <nav className="flex-1 overflow-y-auto px-2 py-4 space-y-1" dir="rtl">
        {navigation.map((item) => {
          const Icon = item.icon
          const isActive = location.pathname === item.path
          return (
            <Link
              key={item.path}
              to={item.path}
              className={clsx(
                'sidebar-link relative group',
                isActive && 'sidebar-link-active'
              )}
              title={isOpen ? undefined : item.label}
            >
              <Icon className="w-5 h-5 flex-shrink-0" aria-hidden="true" />
              <span className={clsx('flex-1 text-right whitespace-nowrap transition-opacity duration-200', isOpen ? 'opacity-100' : 'opacity-0 absolute inset-0')}>
                {item.label}
              </span>
              {isActive && (
                <span className="absolute left-0 top-1/2 -translate-y-1/2 w-1 h-6 bg-primary-600 rounded-r-full" />
              )}
            </Link>
          )
        })}
      </nav>

      <div className="p-4 border-t border-surface-200">
        <div className={clsx('text-xs text-surface-500 text-center transition-opacity duration-200', isOpen ? 'opacity-100' : 'opacity-0')}>
          גרסה 1.0.0
        </div>
      </div>
    </aside>
  )
}