import { Image, Download, RefreshCw, RotateCw, FlipHorizontal, SlidersHorizontal } from 'lucide-react'
import { useState } from 'react'
import { toast } from '@/components/ui/Toaster'

export default function EditImage() {
  const [sourceImage, setSourceImage] = useState<string | null>(null)
  const [resultImage, setResultImage] = useState<string | null>(null)
  const [processing, setProcessing] = useState(false)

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
          <h1 className="text-2xl font-bold text-surface-900">עריכת תמונה</h1>
          <p className="text-surface-500 mt-1">בהירות, ניגודיות, רוויה, חדות, סיבוב והיפוך</p>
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
                <button onClick={() => { setSourceImage(null); setResultImage(null); resetControls(); }} className="btn-ghost">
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
            <h2 className="text-lg font-semibold text-surface-900 mb-4">כלי עריכה</h2>
            <div className="space-y-6">
              <div className="grid grid-cols-2 gap-4">
                <div>
                  <label className="label">בהירות</label>
                  <input
                    type="range"
                    min="0.4"
                    max="1.8"
                    step="0.05"
                    value={brightness}
                    onChange={(e) => setBrightness(Number(e.target.value))}
                    className="slider-input"
                  />
                  <div className="slider-label"><span>{brightness.toFixed(2)}</span></div>
                </div>
                <div>
                  <label className="label">ניגודיות</label>
                  <input
                    type="range"
                    min="0.4"
                    max="1.8"
                    step="0.05"
                    value={contrast}
                    onChange={(e) => setContrast(Number(e.target.value))}
                    className="slider-input"
                  />
                  <div className="slider-label"><span>{contrast.toFixed(2)}</span></div>
                </div>
                <div>
                  <label className="label">רווית צבע</label>
                  <input
                    type="range"
                    min="0"
                    max="2"
                    step="0.05"
                    value={color}
                    onChange={(e) => setColor(Number(e.target.value))}
                    className="slider-input"
                  />
                  <div className="slider-label"><span>{color.toFixed(2)}</span></div>
                </div>
                <div>
                  <label className="label">חדות</label>
                  <input
                    type="range"
                    min="0"
                    max="2.5"
                    step="0.1"
                    value={sharpness}
                    onChange={(e) => setSharpness(Number(e.target.value))}
                    className="slider-input"
                  />
                  <div className="slider-label"><span>{sharpness.toFixed(1)}</span></div>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-4 pt-4 border-t border-surface-200">
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={flip}
                    onChange={(e) => setFlip(e.target.checked)}
                    className="w-4 h-4 accent-primary-600"
                  />
                  <FlipHorizontal className="w-4 h-4" />
                  היפוך אופקי
                </label>
                <div className="flex items-center gap-2">
                  <RotateCw className="w-4 h-4" />
                  <label className="label mb-0">סיבוב</label>
                  <select
                    value={rotate}
                    onChange={(e) => setRotate(Number(e.target.value))}
                    className="input w-32"
                  >
                    <option value={0}>0°</option>
                    <option value={90}>90°</option>
                    <option value={180}>180°</option>
                    <option value={270}>270°</option>
                  </select>
                </div>
                <button onClick={resetControls} className="btn-ghost ml-auto">
                  <RefreshCw className="w-4 h-4 ml-2" />
                  איפוס
                </button>
              </div>
            </div>
          </div>

          <div className="flex gap-4">
            <button
              onClick={handleProcess}
              disabled={processing || !sourceImage}
              className="btn-primary flex-1 py-3 text-lg"
            >
              {processing ? (
                <>
                  <svg className="animate-spin -ml-1 mr-3 h-5 w-5" viewBox="0 0 24 24">
                    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none" />
                    <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
                  </svg>
                  מעבד...
                </>
              ) : (
                <>
                  <SlidersHorizontal className="w-5 h-5 ml-2" />
                  החל עריכה
                </>
              )}
            </button>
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
                <SlidersHorizontal className="w-16 h-16 mx-auto mb-3 opacity-50" />
                <p>התמונה הערוכה תופיע כאן</p>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}