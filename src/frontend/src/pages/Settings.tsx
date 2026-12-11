import { FolderOpen, Save, RefreshCw, Cpu, HardDrive, CheckCircle, AlertCircle } from 'lucide-react'
import { useState } from 'react'
import { toast } from '@/components/ui/Toaster'
import { clsx } from 'clsx'

interface Settings {
  modelDir: string
  videoModelDir: string
  i2vModelDir: string
  pythonPath: string
  defaultCpuOffload: boolean
  defaultWidth: number
  defaultHeight: number
  defaultSteps: number
  defaultGuidance: number
  defaultVideoSteps: number
  defaultVideoGuidance: number
  defaultFps: number
  defaultNumFrames: number
}

const defaultSettings: Settings = {
  modelDir: '',
  videoModelDir: '',
  i2vModelDir: '',
  pythonPath: 'python',
  defaultCpuOffload: true,
  defaultWidth: 768,
  defaultHeight: 768,
  defaultSteps: 28,
  defaultGuidance: 7.0,
  defaultVideoSteps: 20,
  defaultVideoGuidance: 6.0,
  defaultFps: 10,
  defaultNumFrames: 300,
}

export default function SettingsPage() {
  const [settings, setSettings] = useState<Settings>(defaultSettings)
  const [saving, setSaving] = useState(false)
  const [modelStatus, _setModelStatus] = useState<Record<string, { status: string; healthy: boolean }>>({})
  const [checking, setChecking] = useState(false)

  const checkModels = async () => {
    setChecking(true)
    try {
      // TODO: Invoke Tauri command
      // const result = await invoke('scan_model_dirs')
      // setModelStatus(result)
      toast('הפונקציונליות תופעל לאחר חיבור הבקאנד', 'info')
    } catch (error) {
      toast(`שגיאה: ${error}`, 'error')
    } finally {
      setChecking(false)
    }
  }

  const handleSave = async () => {
    setSaving(true)
    try {
      // await invoke('update_settings', { settings })
      toast('הגדרות נשמרו', 'success')
    } catch (error) {
      toast(`שגיאה בשמירה: ${error}`, 'error')
    } finally {
      setSaving(false)
    }
  }

  const openFolderDialog = async (_field: keyof Settings) => {
    // const path = await invoke('dialog_open_folder')
    // setSettings(s => ({ ...s, [field]: path }))
    toast('הפונקציונליות תופעל לאחר חיבור הבקאנד', 'info')
  }

    const ImageIcon = FolderOpen
  const VideoIcon = HardDrive
  const CpuIcon = Cpu
const modelDirs = [    { key: 'modelDir', label: 'תיקיית מודל תמונה (SDXL/SD)', icon: ImageIcon },
    { key: 'videoModelDir', label: 'תיקיית מודל וידאו (Wan/CogVideo)', icon: VideoIcon },
    { key: 'i2vModelDir', label: 'תיקיית מודל אנימציה (I2V)', icon: CpuIcon },
  ] as const

  // Import icons

  return (
    <div className="space-y-6 animate-in max-w-3xl">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-surface-900">הגדרות</h1>
          <p className="text-surface-500 mt-1">הגדרות מודלים, נתיבים וברירות מחדל</p>
        </div>
      </div>

      <div className="card p-6 space-y-6">
        <h2 className="text-lg font-semibold text-surface-900 flex items-center gap-2">
          <FolderOpen className="w-5 h-5" />
          תיקיות מודלים
        </h2>
        <p className="text-sm text-surface-500">
          הגדר את הנתיבים לתיקיות המודלים המקומיות. השאר ריק לשימוש בברירות המחדל.
        </p>

        <div className="space-y-4">
          {modelDirs.map(({ key, label }) => (
            <div key={key} className="space-y-2">
              <label className="label">{label}</label>
              <div className="flex gap-2">
                <input
                  type="text"
                  value={settings[key]}
                  onChange={(e) => setSettings(s => ({ ...s, [key]: e.target.value }))}
                  className="input flex-1"
                  placeholder={`ברירת מחדל: ./${key.replace('Dir', '').toLowerCase()}`}
                  readOnly
                />
                <button
                  onClick={() => openFolderDialog(key)}
                  className="btn-secondary whitespace-nowrap"
                >
                  <FolderOpen className="w-4 h-4 ml-2" />
                  עיון
                </button>
              </div>
              {modelStatus[key] && (
                <div className="flex items-center gap-2 text-sm">
                  {modelStatus[key].healthy ? (
                    <CheckCircle className="w-4 h-4 text-green-600" />
                  ) : (
                    <AlertCircle className="w-4 h-4 text-red-600" />
                  )}
                  <span className={modelStatus[key].healthy ? 'text-green-600' : 'text-red-600'}>
                    {modelStatus[key].status}
                  </span>
                </div>
              )}
            </div>
          ))}
        </div>

        <button onClick={checkModels} disabled={checking} className="btn-primary">
          <RefreshCw className={clsx('w-4 h-4 ml-2', checking && 'animate-spin')} />
          {checking ? 'בודק...' : 'בדוק מודלים'}
        </button>
      </div>

      <div className="card p-6 space-y-6">
        <h2 className="text-lg font-semibold text-surface-900 flex items-center gap-2">
          <Cpu className="w-5 h-5" />
          הגדרות ביצועים
        </h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div>
            <label className="label flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={settings.defaultCpuOffload}
                onChange={(e) => setSettings(s => ({ ...s, defaultCpuOffload: e.target.checked }))}
                className="w-4 h-4 accent-primary-600 rounded"
              />
              <span>CPU Offload מופעל כברירת מחדל</span>
            </label>
            <p className="text-xs text-surface-500 mt-1">מומלץ ל-GPU עם פחות מ-8GB VRAM</p>
          </div>
          <div>
            <label htmlFor="pythonPath" className="label">נתיב Python</label>
            <input
              id="pythonPath"
              type="text"
              value={settings.pythonPath}
              onChange={(e) => setSettings(s => ({ ...s, pythonPath: e.target.value }))}
              className="input"
              placeholder="python או python3"
            />
          </div>
        </div>
      </div>

      <div className="card p-6 space-y-6">
        <h2 className="text-lg font-semibold text-surface-900 flex items-center gap-2">
          <HardDrive className="w-5 h-5" />
          ברירות מחדל ליצירה
        </h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          <div>
            <label htmlFor="defaultWidth" className="label">רוחב ברירת מחדל</label>
            <select
              id="defaultWidth"
              value={settings.defaultWidth}
              onChange={(e) => setSettings(s => ({ ...s, defaultWidth: Number(e.target.value) }))}
              className="input"
            >
              {[512, 576, 640, 704, 768, 832, 896, 960, 1024].map(w => <option key={w} value={w}>{w}</option>)}
            </select>
          </div>
          <div>
            <label htmlFor="defaultHeight" className="label">גובה ברירת מחדל</label>
            <select
              id="defaultHeight"
              value={settings.defaultHeight}
              onChange={(e) => setSettings(s => ({ ...s, defaultHeight: Number(e.target.value) }))}
              className="input"
            >
              {[512, 576, 640, 704, 768, 832, 896, 960, 1024].map(h => <option key={h} value={h}>{h}</option>)}
            </select>
          </div>
          <div>
            <label htmlFor="defaultSteps" className="label">צעדים (תמונה)</label>
            <input
              id="defaultSteps"
              type="number"
              min="10"
              max="60"
              value={settings.defaultSteps}
              onChange={(e) => setSettings(s => ({ ...s, defaultSteps: Number(e.target.value) }))}
              className="input"
            />
          </div>
          <div>
            <label htmlFor="defaultGuidance" className="label">Guidance (תמונה)</label>
            <input
              id="defaultGuidance"
              type="number"
              min="1"
              max="15"
              step="0.5"
              value={settings.defaultGuidance}
              onChange={(e) => setSettings(s => ({ ...s, defaultGuidance: Number(e.target.value) }))}
              className="input"
            />
          </div>
          <div>
            <label htmlFor="defaultVideoSteps" className="label">צעדים (וידאו)</label>
            <input
              id="defaultVideoSteps"
              type="number"
              min="10"
              max="50"
              value={settings.defaultVideoSteps}
              onChange={(e) => setSettings(s => ({ ...s, defaultVideoSteps: Number(e.target.value) }))}
              className="input"
            />
          </div>
          <div>
            <label htmlFor="defaultVideoGuidance" className="label">Guidance (וידאו)</label>
            <input
              id="defaultVideoGuidance"
              type="number"
              min="1"
              max="12"
              step="0.5"
              value={settings.defaultVideoGuidance}
              onChange={(e) => setSettings(s => ({ ...s, defaultVideoGuidance: Number(e.target.value) }))}
              className="input"
            />
          </div>
          <div>
            <label htmlFor="defaultFps" className="label">FPS</label>
            <input
              id="defaultFps"
              type="number"
              min="4"
              max="30"
              value={settings.defaultFps}
              onChange={(e) => setSettings(s => ({ ...s, defaultFps: Number(e.target.value) }))}
              className="input"
            />
          </div>
          <div>
            <label htmlFor="defaultNumFrames" className="label">פריימים</label>
            <input
              id="defaultNumFrames"
              type="number"
              min="8"
              max="3600"
              step="8"
              value={settings.defaultNumFrames}
              onChange={(e) => setSettings(s => ({ ...s, defaultNumFrames: Number(e.target.value) }))}
              className="input"
            />
          </div>
        </div>
      </div>

      <div className="flex justify-end gap-4">
        <button onClick={handleSave} disabled={saving} className="btn-primary px-8 py-3">
          <Save className={clsx('w-4 h-4 ml-2', saving && 'animate-spin')} />
          {saving ? 'שומר...' : 'שמור הגדרות'}
        </button>
      </div>
    </div>
  )
}

// Need to import clsx
