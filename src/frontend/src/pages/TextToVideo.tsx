import { Video, Download, RefreshCw } from 'lucide-react'
import { useState } from 'react'
import { toast } from '@/components/ui/Toaster'

export default function TextToVideo() {
  const [prompt, setPrompt] = useState('')
  const [width, setWidth] = useState(768)
  const [height, setHeight] = useState(768)
  const [steps, setSteps] = useState(20)
  const [guidance, setGuidance] = useState(6.0)
  const [seed, setSeed] = useState(0)
  const [cpuOffload, setCpuOffload] = useState(true)
  const [numFrames, setNumFrames] = useState(300)
  const [fps, setFps] = useState(10)
  const [generating, setGenerating] = useState(false)
  const [resultVideo, setResultVideo] = useState<string | null>(null)
  const [resultMetadata, setResultMetadata] = useState<any>(null)

  const duration = numFrames / fps

  const handleGenerate = async () => {
    if (!prompt.trim()) {
      toast('יש להזין תיאור', 'warning')
      return
    }

    setGenerating(true)
    setResultVideo(null)
    setResultMetadata(null)

    try {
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
          <h1 className="text-2xl font-bold text-surface-900">טקסט לוידאו</h1>
          <p className="text-surface-500 mt-1">צור סרטון MP4 מתיאור טקסטואלי</p>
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
          </div>

          <div className="card p-6">
            <h2 className="text-lg font-semibold text-surface-900 mb-4">פרמטרים</h2>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <label htmlFor="width" className="label">רוחב</label>
                <select id="width" value={width} onChange={(e) => setWidth(Number(e.target.value))} className="input">
                  {[512, 576, 640, 704, 768, 832, 896, 960, 1024].map(w => <option key={w} value={w}>{w}</option>)}
                </select>
              </div>
              <div>
                <label htmlFor="height" className="label">גובה</label>
                <select id="height" value={height} onChange={(e) => setHeight(Number(e.target.value))} className="input">
                  {[512, 576, 640, 704, 768, 832, 896, 960, 1024].map(h => <option key={h} value={h}>{h}</option>)}
                </select>
              </div>
              <div>
                <label htmlFor="steps" className="label">צעדי הסקה</label>
                <input id="steps" type="range" min="10" max="50" value={steps} onChange={(e) => setSteps(Number(e.target.value))} className="slider-input" />
                <div className="slider-label"><span>{steps}</span></div>
              </div>
              <div>
                <label htmlFor="guidance" className="label">Guidance</label>
                <input id="guidance" type="range" min="1" max="12" step="0.5" value={guidance} onChange={(e) => setGuidance(Number(e.target.value))} className="slider-input" />
                <div className="slider-label"><span>{guidance}</span></div>
              </div>
              <div>
                <label htmlFor="numFrames" className="label">מספר פריימים</label>
                <input id="numFrames" type="range" min="8" max="3600" step="8" value={numFrames} onChange={(e) => setNumFrames(Number(e.target.value))} className="slider-input" />
                <div className="slider-label"><span>{numFrames} פריימים (~{duration.toFixed(1)} שניות)</span></div>
              </div>
              <div>
                <label htmlFor="fps" className="label">FPS</label>
                <input id="fps" type="range" min="4" max="30" value={fps} onChange={(e) => setFps(Number(e.target.value))} className="slider-input" />
                <div className="slider-label"><span>{fps} FPS</span></div>
              </div>
              <div>
                <label htmlFor="seed" className="label">Seed (0 = אקראי)</label>
                <div className="flex gap-2">
                  <input id="seed" type="number" min="0" max={2**31 - 1} value={seed} onChange={(e) => setSeed(Number(e.target.value))} className="input flex-1" />
                  <button type="button" onClick={randomSeed} className="btn-secondary"><RefreshCw className="w-4 h-4" /></button>
                </div>
              </div>
              <div>
                <label className="label flex items-center gap-2 cursor-pointer">
                  <input type="checkbox" checked={cpuOffload} onChange={(e) => setCpuOffload(e.target.checked)} className="w-4 h-4 accent-primary-600 rounded" />
                  <span>CPU offload</span>
                </label>
              </div>
            </div>
          </div>

          <div className="flex gap-4">
            <button onClick={handleGenerate} disabled={generating || !prompt.trim()} className="btn-primary flex-1 py-3 text-lg">
              {generating ? (
                <>
                  <svg className="animate-spin -ml-1 mr-3 h-5 w-5" viewBox="0 0 24 24"><circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none" /><path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" /></svg>
                  יוצר וידאו...
                </>
              ) : (
                <>
                  <Video className="w-5 h-5 ml-2" />
                  צור וידאו MP4
                </>
              )}
            </button>
          </div>
        </div>

        <div className="space-y-6">
          <div className="card p-6">
            <h2 className="text-lg font-semibold text-surface-900 mb-4">תוצאה</h2>
            {resultVideo ? (
              <div className="space-y-4">
                <div className="video-player">
                  <video src={resultVideo} controls className="w-full h-full" />
                </div>
                <div className="flex gap-2">
                  <button className="btn-secondary flex-1">
                    <Download className="w-4 h-4 ml-2" />
                    שמור
                  </button>
                  <button className="btn-ghost" onClick={() => setResultVideo(null)}>
                    <RefreshCw className="w-4 h-4 ml-2" />
                    חדש
                  </button>
                </div>
                {resultMetadata && (
                  <details className="text-sm text-surface-600">
                    <summary className="font-medium text-surface-900 cursor-pointer">מטא-דאטה</summary>
                    <pre className="mt-2 p-3 bg-surface-100 rounded-lg overflow-auto max-h-40">{JSON.stringify(resultMetadata, null, 2)}</pre>
                  </details>
                )}
              </div>
            ) : (
              <div className="video-player flex items-center justify-center text-surface-400">
                <Video className="w-16 h-16 opacity-50" />
                <p>הוידאו יופיע כאן לאחר היצירה</p>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}