import { Image, Sparkles, Download, RefreshCw } from 'lucide-react'
import { useState } from 'react'
import { invoke, convertFileSrc } from '@tauri-apps/api/core'
import { toast } from '@/components/ui/Toaster'

export default function TextToImage() {
  const [prompt, setPrompt] = useState('')
  const [negativePrompt, setNegativePrompt] = useState('')
  const [width, setWidth] = useState(768)
  const [height, setHeight] = useState(768)
  const [steps, setSteps] = useState(28)
  const [guidance, setGuidance] = useState(7.0)
  const [seed, setSeed] = useState(0)
  const [cpuOffload, setCpuOffload] = useState(true)
  const [generating, setGenerating] = useState(false)
  const [resultImage, setResultImage] = useState<string | null>(null)
  const [resultMetadata, setResultMetadata] = useState<any>(null)

  const handleGenerate = async () => {
    if (!prompt.trim()) {
      toast('Please enter a prompt', 'warning')
      return
    }

    setGenerating(true)
    setResultImage(null)
    setResultMetadata(null)

    try {
      const result = await invoke<{
        file_path: string
        seed: number
        metadata: Record<string, unknown>
      }>('generate_image', {
        params: {
          prompt: prompt.trim(),
          negative_prompt: negativePrompt.trim() || null,
          width,
          height,
          steps,
          guidance,
          seed: seed > 0 ? seed : null,
          cpu_offload: cpuOffload
        }
      })

      setResultImage(convertFileSrc(result.file_path))
      setResultMetadata({
        ...result.metadata,
        seed: result.seed,
        file_path: result.file_path
      })
    } catch (error) {
      toast(`Generation failed: ${error}`, 'error')
    } finally {
      setGenerating(false)
    }
  }
  const randomSeed = () => setSeed(Math.floor(Math.random() * 2**31))

  return (
    <div className="space-y-6 animate-in">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-surface-900">טקסט לתמונה</h1>
          <p className="text-surface-500 mt-1">צור תמונה חדשה מתיאור טקסטואלי</p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 space-y-6">
          <div className="card p-6">
            <h2 className="text-lg font-semibold text-surface-900 mb-4">פרומפט</h2>
            <label htmlFor="prompt" className="label">תארו את הסצנה (עברית או אנגלית)</label>
            <textarea
              id="prompt"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              className="input h-32 resize-none"
              placeholder="תמונה של אישה ערומה עומדת במטבח רוחצת כלים..."
              dir="rtl"
            />
            <label htmlFor="negativePrompt" className="label mt-4">Negative Prompt (אופציונלי)</label>
            <textarea
              id="negativePrompt"
              value={negativePrompt}
              onChange={(e) => setNegativePrompt(e.target.value)}
              className="input h-24 resize-none"
              placeholder="deformed face, asymmetric eyes, bad anatomy..."
              dir="ltr"
            />
          </div>

          <div className="card p-6">
            <h2 className="text-lg font-semibold text-surface-900 mb-4">פרמטרים</h2>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <label htmlFor="width" className="label">רוחב (Width)</label>
                <select id="width" value={width} onChange={(e) => setWidth(Number(e.target.value))} className="input">
                  {[512, 576, 640, 704, 768, 832, 896, 960, 1024, 1088, 1152, 1216, 1280].map(w => (
                    <option key={w} value={w}>{w}</option>
                  ))}
                </select>
              </div>
              <div>
                <label htmlFor="height" className="label">גובה (Height)</label>
                <select id="height" value={height} onChange={(e) => setHeight(Number(e.target.value))} className="input">
                  {[512, 576, 640, 704, 768, 832, 896, 960, 1024, 1088, 1152, 1216, 1280].map(h => (
                    <option key={h} value={h}>{h}</option>
                  ))}
                </select>
              </div>
              <div>
                <label htmlFor="steps" className="label">צעדי הסקה (Steps)</label>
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
                <label htmlFor="guidance" className="label">עוצמת הנחיה (Guidance)</label>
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
                  <span>הפעל Sequential CPU offload (חיסכון VRAM)</span>
                </label>
              </div>
            </div>
          </div>

          <div className="flex gap-4">
            <button
              onClick={handleGenerate}
              disabled={generating || !prompt.trim()}
              className="btn-primary flex-1 py-3 text-lg"
            >
              {generating ? (
                <>
                  <svg className="animate-spin -ml-1 mr-3 h-5 w-5" viewBox="0 0 24 24">
                    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none" />
                    <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
                  </svg>
                  יוצר...
                </>
              ) : (
                <>
                  <Sparkles className="w-5 h-5 ml-2" />
                  צור תמונה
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
                  <img src={resultImage} alt="Generated" className="w-full h-full object-cover" />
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
                {resultMetadata && (
                  <details className="text-sm text-surface-600">
                    <summary className="font-medium text-surface-900 cursor-pointer">מטא-דאטה</summary>
                    <pre className="mt-2 p-3 bg-surface-100 rounded-lg overflow-auto max-h-40">
                      {JSON.stringify(resultMetadata, null, 2)}
                    </pre>
                  </details>
                )}
              </div>
            ) : (
              <div className="image-preview text-center text-surface-400">
                <Image className="w-16 h-16 mx-auto mb-3 opacity-50" />
                <p>התמונה תופיע כאן לאחר היצירה</p>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}