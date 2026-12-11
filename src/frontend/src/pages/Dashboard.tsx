import { LayoutDashboard, Cpu, HardDrive, Database, AlertCircle, TrendingUp , Video } from 'lucide-react'

const stats = [
  { label: 'מודל תמונה', value: 'בודק...', icon: Database, color: 'primary' },
  { label: 'מודל וידאו', value: 'בודק...', icon: Video, color: 'primary' },
  { label: 'מודל אנימציה', value: 'בודק...', icon: Cpu, color: 'primary' },
  { label: 'CUDA', value: 'בודק...', icon: Cpu, color: 'green' },
  { label: 'תמונות PNG', value: '0', icon: HardDrive, color: 'blue' },
  { label: 'סרטוני MP4', value: '0', icon: HardDrive, color: 'purple' },
]

export default function Dashboard() {
  return (
    <div className="space-y-6 animate-in">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-surface-900">דשבורד</h1>
          <p className="text-surface-500 mt-1">סקירת מצב המערכת וסטטיסטיקות</p>
        </div>
        <button className="btn-primary" onClick={() => window.location.reload()}>
          <TrendingUp className="w-4 h-4 ml-2" />
          רענן
        </button>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6 gap-4">
        {stats.map((stat, i) => (
          <div key={i} className="card p-5">
            <div className="flex items-center gap-4">
              <div className={`p-3 rounded-xl bg-${stat.color}-100`}>
                <stat.icon className={`w-6 h-6 text-${stat.color}-600`} />
              </div>
              <div>
                <p className="text-sm text-surface-500">{stat.label}</p>
                <p className="text-xl font-bold text-surface-900">{stat.value}</p>
              </div>
            </div>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="card p-6">
          <h2 className="text-lg font-semibold text-surface-900 mb-4">פעולות מהירות</h2>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <a href="/text-to-image" className="card-hover p-5 text-center group">
              <LayoutDashboard className="w-10 h-10 mx-auto text-primary-600 group-hover:scale-110 transition-transform" />
              <h3 className="mt-3 font-medium text-surface-900">טקסט לתמונה</h3>
              <p className="text-sm text-surface-500 mt-1">צור תמונה חדשה מתיאור</p>
            </a>
            <a href="/text-to-video" className="card-hover p-5 text-center group">
              <Video className="w-10 h-10 mx-auto text-primary-600 group-hover:scale-110 transition-transform" />
              <h3 className="mt-3 font-medium text-surface-900">טקסט לוידאו</h3>
              <p className="text-sm text-surface-500 mt-1">צור סרטון מתיאור</p>
            </a>
            <a href="/image-to-video" className="card-hover p-5 text-center group">
              <HardDrive className="w-10 h-10 mx-auto text-primary-600 group-hover:scale-110 transition-transform" />
              <h3 className="mt-3 font-medium text-surface-900">תמונה לוידאו</h3>
              <p className="text-sm text-surface-500 mt-1">הנפש תמונה קיימת</p>
            </a>
            <a href="/gallery" className="card-hover p-5 text-center group">
              <Database className="w-10 h-10 mx-auto text-primary-600 group-hover:scale-110 transition-transform" />
              <h3 className="mt-3 font-medium text-surface-900">גלריה</h3>
              <p className="text-sm text-surface-500 mt-1">צפה ונהל נכסים</p>
            </a>
          </div>
        </div>

        <div className="card p-6">
          <h2 className="text-lg font-semibold text-surface-900 mb-4">מצב מודלים</h2>
          <div className="space-y-3">
            <div className="flex items-center justify-between p-3 bg-surface-50 rounded-lg">
              <div className="flex items-center gap-3">
                <div className="p-2 bg-amber-100 rounded-lg">
                  <AlertCircle className="w-5 h-5 text-amber-600" />
                </div>
                <div>
                  <p className="font-medium text-surface-900">מודל תמונה</p>
                  <p className="text-sm text-surface-500">לא נטען - הגדר תיקיית מודל בהגדרות</p>
                </div>
              </div>
              <span className="badge-warning">ממתין</span>
            </div>
            <div className="flex items-center justify-between p-3 bg-surface-50 rounded-lg">
              <div className="flex items-center gap-3">
                <div className="p-2 bg-amber-100 rounded-lg">
                  <AlertCircle className="w-5 h-5 text-amber-600" />
                </div>
                <div>
                  <p className="font-medium text-surface-900">מודל וידאו</p>
                  <p className="text-sm text-surface-500">לא נטען - הגדר תיקיית מודל בהגדרות</p>
                </div>
              </div>
              <span className="badge-warning">ממתין</span>
            </div>
            <div className="flex items-center justify-between p-3 bg-surface-50 rounded-lg">
              <div className="flex items-center gap-3">
                <div className="p-2 bg-amber-100 rounded-lg">
                  <AlertCircle className="w-5 h-5 text-amber-600" />
                </div>
                <div>
                  <p className="font-medium text-surface-900">מודל אנימציה (I2V)</p>
                  <p className="text-sm text-surface-500">לא נטען - הגדר תיקיית מודל בהגדרות</p>
                </div>
              </div>
              <span className="badge-warning">ממתין</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}