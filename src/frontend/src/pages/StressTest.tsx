import { Cpu, Play, Square, Download, RefreshCw, AlertTriangle } from 'lucide-react'
import { useState } from 'react'
import { toast } from '@/components/ui/Toaster'

export default function StressTest() {
  const [prompt, setPrompt] = useState('beautiful landscape, photorealistic, cinematic lighting')
  const [width, setWidth] = useState(768)
  const [height, setHeight] = useState(768)
  const [steps, setSteps] = useState(20)
  const [guidance, setGuidance] = useState(6.0)
  const [seed, setSeed] = useState(0)
  const [cpuOffload, setCpuOffload] = useState(true)
  const [fps, setFps] = useState(10)
  const [running, setRunning] = useState(false)
  const [progress, setProgress] = useState(0)
  const [resultVideo, setResultVideo] = useState<string | null>(null)
  const [, setResultMetadata] = useState<any>(null)
  const [qaReport, setQaReport] = useState<any>(null)

  const targetSeconds = 300
  const targetFrames = Math.min(3600, targetSeconds * fps)

  const handleRun = async () => {
    if (!prompt.trim()) {
      toast('יש להזין תיאור', 'warning')
      return
    }

    setRunning(true)
    setProgress(0)
    setResultVideo(null)
    setResultMetadata(null)
    setQaReport(null)

    // Simulate progress
    const interval = setInterval(() => {
      setProgress(p => Math.min(95, p + Math.random() * 5))
    }, 2000)

    try {
      toast('הפונקציונליות תופעל לאחר חיבור הבקאנד', 'info')
    } catch (error) {
      toast(`שגיאה: ${error}`, 'error')
    } finally {
      clearInterval(interval)
      setRunning(false)
      setProgress(0)
    }
  }

  const randomSeed = () => setSeed(Math.floor(Math.random() * 2**31))

  return (
    <div className="space-y-6 animate-in">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-surface-900">בדיקת 5 דקות (Stress Test)</h1>
          <p className="text-surface-500 mt-1">הרץ בדיקה מלאה: 300 שניות וידאו, אימות תקינות פריימים</p>
        </div>
      </div>

      <div className="card p-6 border-amber-200 bg-amber-50">
        <div className="flex items-start gap-3">
          <AlertTriangle className="w-5 h-5 text-amber-600 mt-0.5 flex-shrink-0" />
          <div className="text-sm text-amber-800">
            <p className="font-medium mb-1">אזהרה: בדיקה כבדה</p>
            <p>בדיקה זו יוצרת וידאו באורך 5 דקות ({targetFrames} פריימים ב-{fps} FPS). זה עשוי לקחת זמן רב ולצרוך משאבי GPU/CPU משמעותיים. ודא שיש מספיק מקום בדיסק וזיכרון.</p>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 space-y-6">
          <div className="card p-6">
            <h2 className="text-lg font-semibold text-surface-900 mb-4">פרומפט</h2>
            <label htmlFor="prompt" className="label">תיאור הסצנה</label>
            <textarea
              id="prompt"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              className="input h-32 resize-none"
              dir="ltr"
            />
          </div>

          <div className="card p-6">
            <h2 className="text-lg font-semibold text-surface-900 mb-4">פרמטרים</h2>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <label htmlFor="width" className="label">רוחב</label>
                <select id="width" value={width} onChange={(e) => setWidth(Number(e.target.value))} className="input">
                  {[512, 576, 640, 704, 768].map(w => <option key={w} value={w}>{w}</option>)}
                </select>
              </div>
              <div>
                <label htmlFor="height" className="label">גובה</label>
                <select id="height" value={height} onChange={(e) => setHeight(Number(e.target.value))} className="input">
                  {[512, 576, 640, 704, 768].map(h => <option key={h} value={h}>{h}</option>)}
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
                <label htmlFor="fps" className="label">FPS</label>
                <input id="fps" type="range" min="4" max="30" value={fps} onChange={(e) => setFps(Number(e.target.value))} className="slider-input" />
                <div className="slider-label"><span>{fps} FPS = {targetFrames} פריימים ({targetSeconds} שניות)</span></div>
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
            <button
              onClick={handleRun}
              disabled={running || !prompt.trim()}
              className="btn-primary flex-1 py-3 text-lg"
            >
              {running ? (
                <>
                  <Square className="w-5 h-5 ml-2" />
                  עצור בדיקה
                </>
              ) : (
                <>
                  <Play className="w-5 h-5 ml-2" />
                  התחל בדיקת 5 דקות
                </>
              )}
            </button>
          </div>

          {running && (
            <div className="card p-6 border-primary-200 bg-primary-50">
              <h3 className="font-medium text-surface-900 mb-4">התקדמות</h3>
              <div className="progress-bar">
                <div className="progress-fill" style={{ width: `${progress}%` }} />
              </div>
              <p className="text-sm text-surface-600 mt-2 text-center">{progress.toFixed(0)}% - מוערך: {(progress / 100) * targetSeconds * 2} דקות</p>
            </div>
          )}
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
                  <button className="btn-ghost" onClick={() => { setResultVideo(null); setQaReport(null); }}>
                    <RefreshCw className="w-4 h-4 ml-2" />
                    חדש
                  </button>
                </div>
                {qaReport && (
                  <div className="space-y-2 text-sm">
                    <h4 className="font-medium text-surface-900">דו\"ח איכות (QA)</h4>
                    <div className="grid grid-cols-2 gap-2 text-surface-600">
                      <div>קיים: <span className="font-medium">{qaReport.exists ? 'כן' : 'לא'}</span></div>
                      <div>גודל: <span className="font-medium">{qaReport.size_kb} KB</span></div>
                      <div>פריימים: <span className="font-medium">{qaReport.frame_count}</span></div>
                      <div>FPS: <span className="font-medium">{qaReport.fps}</span></div>
                      <div>משך: <span className="font-medium">{qaReport.duration_sec} שניות</span></div>
                      <div>בהירות ממוצעת: <span className="font-medium">{qaReport.avg_brightness}</span></div>
                      <div>פירוט: <span className="font-medium">{qaReport.avg_detail_std}</span></div>
                      <div>
                        עבר: <span className={`font-medium ${qaReport.passed ? 'text-green-600' : 'text-red-600'}`}>
                          {qaReport.passed ? '✓ תקין' : '✗ נכשל'}
                        </span>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <div className="video-player flex items-center justify-center text-surface-400">
                <Cpu className="w-16 h-16 opacity-50" />
                <p>תוצאות הבדיקה יופיעו כאן</p>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}