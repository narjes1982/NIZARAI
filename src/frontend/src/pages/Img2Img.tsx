import { Upload, Download, RefreshCw, Layers } from 'lucide-react'
import { useState } from 'react'
import { toast } from '@/components/ui/Toaster'

export default function Img2Img() {
  const [prompt, setPrompt] = useState('')
  const [strength, setStrength] = useState(0.38)
  const [steps, setSteps] = useState(28)
  const [guidance, setGuidance] = useState(7.0)
  const [seed, setSeed] = useState(0)
  const [cpuOffload, setCpuOffload] = useState(true)
  const [sourceImage, setSourceImage] = useState<string | null>(null)
  const [, setSourceImageFile] = useState<File | null>(null)
  const [generating, setGenerating] = useState(false)
  const [resultImage, setResultImage] = useState<string | null>(null)

  const handleFileSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (file) {
      setSourceImageFile(file)
      const url = URL.createObjectURL(file)
      setSourceImage(url)
    }
  }

  const handleGenerate = async () => {
    if (!sourceImage) {
      toast('יש לבחור תמונת מקור', 'warning')
      return
    }
    if (!prompt.trim()) {
      toast('יש להזין תיאור לשינוי', 'warning')
      return
    }

    setGenerating(true)
    setResultImage(null)

    try {
      // TODO: Invoke Tauri command
      toast('הפונקציונליות תופעל לאחר חיבור הבקאנד', 'info')
    } catch (error) {
      toast(`שגיאה: ${error}`, 'error')
    } finally {
      setGenerating(false)
    }
  }

  const randomSeed = () => setSeed(Math.floor(Math.random() * 2**31))

  return (
    <div className="space-y-6 animate-in">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-surface-900">תמונה לתמונה (Img2Img)</h1>
          <p className="text-surface-500 mt-1">ערוך תמונה קיימת תוך שמירה על הקומפוזיציה</p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 space-y-6">
          <div className="card p-6">
            <h2 className="text-lg font-semibold text-surface-900 mb-4">תמונת מקור</h2>
            <div className="flex gap-4">
              <label className="btn-secondary flex-1 cursor-pointer">
                <Upload className="w-4 h-4 ml-2" />
                בחר קובץ
                <input type="file" accept="image/*" onChange={handleFileSelect} className="hidden" />
              </label>
              {sourceImage && (
                <button
                  onClick={() => { setSourceImage(null); setSourceImageFile(null) }}
                  className="btn-ghost"
                >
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
            <h2 className="text-lg font-semibold text-surface-900 mb-4">פרומפט שינוי</h2>
            <label htmlFor="prompt" className="label">מה לשנות בתמונה? (עברית או אנגלית)</label>
            <textarea
              id="prompt"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              className="input h-32 resize-none"
              placeholder="למשל: תאורה רכה וטבעית, פרטים חדים, צבעים מאוזנים..."
              dir="rtl"
            />
          </div>

          <div className="card p-6">
            <h2 className="text-lg font-semibold text-surface-900 mb-4">פרמטרים</h2>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <label htmlFor="strength" className="label">עוצמה (Strength)</label>
                <input
                  id="strength"
                  type="range"
                  min="0.2"
                  max="0.5"
                  step="0.02"
                  value={strength}
                  onChange={(e) => setStrength(Number(e.target.value))}
                  className="slider-input"
                />
                <div className="slider-label"><span>Strength</span><span>{strength.toFixed(2)}</span></div>
                <p className="text-xs text-surface-500 mt-1">ערך נמוך = שומר יותר על המקור</p>
              </div>
              <div>
                <label htmlFor="steps" className="label">צעדי הסקה</label>
                <input
                  id="steps"
                  type="range"
                  min="10"
                  max="60"
                  value={steps}
                  onChange={(e) => setSteps(Number(e.target.value))}
                  className="slider-input"
                />
                <div className="slider-label"><span>צעדים</span><span>{steps}</span></div>
              </div>
              <div>
                <label htmlFor="guidance" className="label">Guidance Scale</label>
                <input
                  id="guidance"
                  type="range"
                  min="1"
                  max="15"
                  step="0.5"
                  value={guidance}
                  onChange={(e) => setGuidance(Number(e.target.value))}
                  className="slider-input"
                />
                <div className="slider-label"><span>Guidance</span><span>{guidance}</span></div>
              </div>
              <div>
                <label htmlFor="seed" className="label">Seed (0 = אקראי)</label>
                <div className="flex gap-2">
                  <input
                    id="seed"
                    type="number"
                    min="0"
                    max={2**31 - 1}
                    value={seed}
                    onChange={(e) => setSeed(Number(e.target.value))}
                    className="input flex-1"
                  />
                  <button type="button" onClick={randomSeed} className="btn-secondary">
                    <RefreshCw className="w-4 h-4" />
                  </button>
                </div>
              </div>
              <div>
                <label className="label flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={cpuOffload}
                    onChange={(e) => setCpuOffload(e.target.checked)}
                    className="w-4 h-4 accent-primary-600 rounded"
                  />
                  <span>CPU offload</span>
                </label>
              </div>
            </div>
          </div>

          <div className="flex gap-4">
            <button
              onClick={handleGenerate}
              disabled={generating || !sourceImage || !prompt.trim()}
              className="btn-primary flex-1 py-3 text-lg"
            >
              {generating ? (
                <>
                  <svg className="animate-spin -ml-1 mr-3 h-5 w-5" viewBox="0 0 24 24">
                    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none" />
                    <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
                  </svg>
                  מעבד...
                </>
              ) : (
                <>
                  <Layers className="w-5 h-5 ml-2" />
                  הפעל Img2Img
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
                <Layers className="w-16 h-16 mx-auto mb-3 opacity-50" />
                <p>התמונה הערוכה תופיע כאן</p>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}