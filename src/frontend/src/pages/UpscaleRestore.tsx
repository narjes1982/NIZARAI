import { Image, RotateCcw, Download, RefreshCw, Zap, ScanEye } from 'lucide-react'
import { useState } from 'react'
import { toast } from '@/components/ui/Toaster'

type Tool = 'upscale' | 'restore' | 'smart-enhance' | 'edit'

export default function UpscaleRestore() {
  const [activeTool, setActiveTool] = useState<Tool>('upscale')
  const [sourceImage, setSourceImage] = useState<string | null>(null)
  const [resultImage, setResultImage] = useState<string | null>(null)
  const [processing, setProcessing] = useState(false)

  // Upscale params
  const [upscaleFactor, setUpscaleFactor] = useState(2.0)

  // Edit params (shared with restore/enhance)
  const [brightness, setBrightness] = useState(1.0)
  const [contrast, setContrast] = useState(1.0)
  const [color, setColor] = useState(1.0)
  const [sharpness, setSharpness] = useState(1.0)
  const [rotate, setRotate] = useState(0)
  const [flip, setFlip] = useState(false)

  const handleFileSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (file) {
      const url = URL.createObjectURL(file)
      setSourceImage(url)
      setResultImage(null)
    }
  }

  const handleProcess = async () => {
    if (!sourceImage) {
      toast('יש לבחור תמונה תחילה', 'warning')
      return
    }

    setProcessing(true)
    try {
      toast('הפונקציונליות תופעל לאחר חיבור הבקאנד', 'info')
    } catch (error) {
      toast(`שגיאה: ${error}`, 'error')
    } finally {
      setProcessing(false)
    }
  }

  const resetControls = () => {
    setBrightness(1.0)
    setContrast(1.0)
    setColor(1.0)
    setSharpness(1.0)
    setRotate(0)
    setFlip(false)
  }

  return (
    <div className="space-y-6 animate-in">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-surface-900">הגדלה ושחזור</h1>
          <p className="text-surface-500 mt-1">הגדל רזולוציה, שחזר תמונות ישנות, שפר אוטומטית</p>
        </div>
      </div>

      <div className="card p-4">
        <div className="flex gap-2 border-b border-surface-200 pb-4">
          {(['upscale', 'restore', 'smart-enhance'] as Tool[]).map((tool) => (
            <button
              key={tool}
              onClick={() => { setActiveTool(tool); resetControls(); setResultImage(null); }}
              className={`flex-1 py-2.5 px-4 rounded-lg text-sm font-medium transition-all ${
                activeTool === tool
                  ? 'bg-primary-600 text-white shadow-md'
                  : 'text-surface-600 hover:bg-surface-100'
              }`}
            >
              {tool === 'upscale' && <Zap className="w-4 h-4 ml-2 inline" />}
              {tool === 'restore' && <RotateCcw className="w-4 h-4 ml-2 inline" />}
              {tool === 'smart-enhance' && <ScanEye className="w-4 h-4 ml-2 inline" />}
              {tool === 'upscale' && 'הגדלה (Upscale)'}
              {tool === 'restore' && 'שחזור ישנה'}
              {tool === 'smart-enhance' && 'שיפור חכם (AI)'}
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 space-y-6">
          <div className="card p-6">
            <h2 className="text-lg font-semibold text-surface-900 mb-4">תמונת מקור</h2>
            <div className="flex gap-4">
              <label className="btn-secondary flex-1 cursor-pointer">
                <Image className="w-4 h-4 ml-2" />
                בחר תמונה
                <input type="file" accept="image/*" onChange={handleFileSelect} className="hidden" />
              </label>
              {sourceImage && (
                <button onClick={() => { setSourceImage(null); setResultImage(null); }} className="btn-ghost">
                  <RefreshCw className="w-4 h-4 ml-2" />
                  החלף
                </button>
              )}
            </div>
            {sourceImage && (
              <div className="mt-4 image-preview">
                <img src={sourceImage} alt="Source" className="w-full h-full object-cover" />
              </div>
            )}
          </div>

          <div className="card p-6">
            <h2 className="text-lg font-semibold text-surface-900 mb-4">
              {activeTool === 'upscale' && 'הגדרות הגדלה'}
              {activeTool === 'restore' && 'הגדרות שחזור (אוטומטי)'}
              {activeTool === 'smart-enhance' && 'שיפור חכם אוטומטי (AI Metrics)'}
            </h2>

            {activeTool === 'upscale' && (
              <div className="space-y-4">
                <div>
                  <label htmlFor="upscaleFactor" className="label">פקטור הגדלה</label>
                  <select
                    id="upscaleFactor"
                    value={upscaleFactor}
                    onChange={(e) => setUpscaleFactor(Number(e.target.value))}
                    className="input"
                  >
                    <option value={1.5}>1.5x</option>
                    <option value={2.0}>2.0x</option>
                    <option value={3.0}>3.0x</option>
                    <option value={4.0}>4.0x</option>
                  </select>
                </div>
              </div>
            )}

            {activeTool === 'restore' && (
              <div className="space-y-4">
                <p className="text-surface-600">שחזור אוטומטי: איזון תאורה, הפחתת רעש, שיפור חדות</p>
                <button onClick={handleProcess} disabled={processing || !sourceImage} className="btn-primary w-full">
                  <RotateCcw className="w-4 h-4 ml-2" />
                  {processing ? 'משחזר...' : 'שחזר תמונה'}
                </button>
              </div>
            )}

            {activeTool === 'smart-enhance' && (
              <div className="space-y-4">
                <p className="text-surface-600">ניתוח מדדי תמונה (בהירות, ניגודיות, חדות) והחלה אוטומטית</p>
                <button onClick={handleProcess} disabled={processing || !sourceImage} className="btn-primary w-full">
                  <ScanEye className="w-4 h-4 ml-2" />
                  {processing ? 'מנתח ומשפר...' : 'שפר אוטומטית'}
                </button>
              </div>
            )}

            {activeTool === 'upscale' && (
              <button onClick={handleProcess} disabled={processing || !sourceImage} className="btn-primary w-full mt-4">
                <Zap className="w-4 h-4 ml-2" />
                {processing ? 'מגדיל...' : 'הגדל תמונה'}
              </button>
            )}

            {activeTool === 'edit' && (
              <div className="space-y-4">
                <div className="grid grid-cols-2 gap-4">
                  <div>
                    <label className="label">בהירות</label>
                    <input type="range" min="0.4" max="1.8" step="0.05" value={brightness} onChange={(e) => setBrightness(Number(e.target.value))} className="slider-input" />
                    <div className="slider-label"><span>{brightness.toFixed(2)}</span></div>
                  </div>
                  <div>
                    <label className="label">ניגודיות</label>
                    <input type="range" min="0.4" max="1.8" step="0.05" value={contrast} onChange={(e) => setContrast(Number(e.target.value))} className="slider-input" />
                    <div className="slider-label"><span>{contrast.toFixed(2)}</span></div>
                  </div>
                  <div>
                    <label className="label">רווית צבע</label>
                    <input type="range" min="0" max="2" step="0.05" value={color} onChange={(e) => setColor(Number(e.target.value))} className="slider-input" />
                    <div className="slider-label"><span>{color.toFixed(2)}</span></div>
                  </div>
                  <div>
                    <label className="label">חדות</label>
                    <input type="range" min="0" max="2.5" step="0.1" value={sharpness} onChange={(e) => setSharpness(Number(e.target.value))} className="slider-input" />
                    <div className="slider-label"><span>{sharpness.toFixed(1)}</span></div>
                  </div>
                </div>
                <div className="flex items-center gap-4">
                  <label className="flex items-center gap-2 cursor-pointer">
                    <input type="checkbox" checked={flip} onChange={(e) => setFlip(e.target.checked)} className="w-4 h-4 accent-primary-600" />
                    היפוך אופקי
                  </label>
                  <div>
                    <label className="label">סיבוב</label>
                    <select value={rotate} onChange={(e) => setRotate(Number(e.target.value))} className="input w-32">
                      <option value={0}>0°</option>
                      <option value={90}>90°</option>
                      <option value={180}>180°</option>
                      <option value={270}>270°</option>
                    </select>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>

        <div className="space-y-6">
          <div className="card p-6">
            <h2 className="text-lg font-semibold text-surface-900 mb-4">תוצאה</h2>
            {resultImage ? (
              <div className="space-y-4">
                <div className="image-preview">
                  <img src={resultImage} alt="Result" className="w-full h-full object-cover" />
                </div>
                <div className="flex gap-2">
                  <button className="btn-secondary flex-1">
                    <Download className="w-4 h-4 ml-2" />
                    שמור
                  </button>
                  <button className="btn-ghost" onClick={() => setResultImage(null)}>
                    <RefreshCw className="w-4 h-4 ml-2" />
                    חדש
                  </button>
                </div>
              </div>
            ) : (
              <div className="image-preview text-center text-surface-400">
                <Image className="w-16 h-16 mx-auto mb-3 opacity-50" />
                <p>התמונה המעובדת תופיע כאן</p>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}