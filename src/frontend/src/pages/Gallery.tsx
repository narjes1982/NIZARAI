import { clsx } from 'clsx'
import { Image, Video, Trash2, Download, Filter, RefreshCw, ChevronLeft, ChevronRight } from 'lucide-react'
import { useState, useEffect } from 'react'
import { toast } from '@/components/ui/Toaster'

interface Asset {
  name: string
  path: string
  type: 'image' | 'video'
  size: number
  created: string
  metadata?: any
}

export default function Gallery() {
  const [assets, setAssets] = useState<Asset[]>([])
  const [loading, setLoading] = useState(false)
  const [filterType, setFilterType] = useState<'all' | 'image' | 'video'>('all')
  const [seedFilter, setSeedFilter] = useState(0)
  const [limit, setLimit] = useState(12)
  const [currentPage, setCurrentPage] = useState(1)

  const loadAssets = async () => {
    setLoading(true)
    try {
      // TODO: Invoke Tauri command
      // const result = await invoke('list_assets', { limit, seedFilter: seedFilter || null, type: filterType })
      // setAssets(result)
      toast('הפונקציונליות תופעל לאחר חיבור הבקאנד', 'info')
    } catch (error) {
      toast(`שגיאה בטעינה: ${error}`, 'error')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadAssets()
  }, [filterType, seedFilter, limit])

  const handleDelete = async (asset: Asset) => {
    if (!window.confirm(`למחוק את ${asset.name}?`)) return
    try {
      // await invoke('delete_asset', { path: asset.path })
      setAssets(prev => prev.filter(a => a.name !== asset.name))
      toast('נמחק בהצלחה', 'success')
    } catch (error) {
      toast(`שגיאה במחיקה: ${error}`, 'error')
    }
  }

  const formatSize = (bytes: number) => {
    if (bytes < 1024) return `${bytes} B`
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
  }

  const filteredAssets = assets.filter(a => filterType === 'all' || a.type === filterType)

  return (
    <div className="space-y-6 animate-in">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-surface-900">גלריה</h1>
          <p className="text-surface-500 mt-1">תמונות וסרטונים שנוצרו</p>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <select
            value={filterType}
            onChange={(e) => setFilterType(e.target.value as any)}
            className="input w-40"
          >
            <option value="all">הכל</option>
            <option value="image">תמונות</option>
            <option value="video">סרטונים</option>
          </select>
          <div className="flex items-center gap-2">
            <Filter className="w-4 h-4 text-surface-400" />
            <input
              type="number"
              placeholder="סנן לפי Seed (0=ללא)"
              value={seedFilter}
              onChange={(e) => setSeedFilter(Number(e.target.value))}
              className="input w-36"
              min={0}
              max={2**31 - 1}
            />
          </div>
          <select
            value={limit}
            onChange={(e) => setLimit(Number(e.target.value))}
            className="input w-28"
          >
            <option value={6}>6 פריטים</option>
            <option value={12}>12 פריטים</option>
            <option value={24}>24 פריטים</option>
            <option value={50}>50 פריטים</option>
          </select>
          <button onClick={loadAssets} disabled={loading} className="btn-secondary">
            <RefreshCw className={clsx('w-4 h-4 ml-2', loading && 'animate-spin')} />
            רענן
          </button>
        </div>
      </div>

      {loading ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
          {[...Array(8)].map((_, i) => (
            <div key={i} className="card animate-pulse">
              <div className="aspect-square bg-surface-200" />
              <div className="p-4 space-y-2">
                <div className="h-4 bg-surface-200 rounded w-3/4" />
                <div className="h-3 bg-surface-200 rounded w-1/2" />
              </div>
            </div>
          ))}
        </div>
      ) : filteredAssets.length === 0 ? (
        <div className="card p-12 text-center">
          <Image className="w-16 h-16 mx-auto text-surface-300 mb-4" />
          <h3 className="text-lg font-medium text-surface-900 mb-1">אין נכסים</h3>
          <p className="text-surface-500">צור תמונות או סרטונים כדי שיופיעו כאן</p>
        </div>
      ) : (
        <>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
            {filteredAssets.map((asset) => (
              <div key={asset.name} className="card-hover group">
                {asset.type === 'image' ? (
                  <div className="aspect-square overflow-hidden relative">
                    <img
                      src={`file://${asset.path}`}
                      alt={asset.name}
                      className="w-full h-full object-cover transition-transform duration-300 group-hover:scale-105"
                      loading="lazy"
                    />
                    <div className="absolute inset-0 bg-black/0 group-hover:bg-black/20 transition-colors flex items-center justify-center">
                      <div className="opacity-0 group-hover:opacity-100 transition-opacity flex gap-2">
                        <button className="btn-secondary p-2" title="הורד">
                          <Download className="w-4 h-4" />
                        </button>
                        <button
                          onClick={() => handleDelete(asset)}
                          className="btn-danger p-2"
                          title="מחק"
                        >
                          <Trash2 className="w-4 h-4" />
                        </button>
                      </div>
                    </div>
                  </div>
                ) : (
                  <div className="aspect-video overflow-hidden relative bg-surface-900">
                    <video
                      src={`file://${asset.path}`}
                      className="w-full h-full object-cover"
                      muted
                      preload="metadata"
                    />
                    <div className="absolute inset-0 bg-black/0 group-hover:bg-black/20 transition-colors flex items-center justify-center">
                      <div className="opacity-0 group-hover:opacity-100 transition-opacity flex gap-2">
                        <button className="btn-secondary p-2" title="הורד">
                          <Download className="w-4 h-4" />
                        </button>
                        <button
                          onClick={() => handleDelete(asset)}
                          className="btn-danger p-2"
                          title="מחק"
                        >
                          <Trash2 className="w-4 h-4" />
                        </button>
                      </div>
                    </div>
                    <div className="absolute bottom-2 right-2 bg-black/70 text-white text-xs px-2 py-1 rounded">
                      {asset.metadata?.num_frames || '?'} frames
                    </div>
                  </div>
                )}
                <div className="p-3">
                  <p className="text-sm font-medium text-surface-900 truncate" title={asset.name}>
                    {asset.name}
                  </p>
                  <div className="flex items-center justify-between mt-1 text-xs text-surface-500">
                    <span>{formatSize(asset.size)}</span>
                    <span>
                      {asset.type === 'image' ? (
                        <>
                          <Image className="w-3 h-3 inline ml-1" />
                          תמונה
                        </>
                      ) : (
                        <>
                          <Video className="w-3 h-3 inline ml-1" />
                          וידאו
                        </>
                      )}
                    </span>
                  </div>
                  {asset.metadata && (
                    <details className="mt-2">
                      <summary className="text-xs text-surface-400 cursor-pointer">מטא-דאטה</summary>
                      <pre className="mt-1 text-xs text-surface-500 bg-surface-100 p-2 rounded max-h-24 overflow-auto">
                        {JSON.stringify(asset.metadata, null, 2)}
                      </pre>
                    </details>
                  )}
                </div>
              </div>
            ))}
          </div>

          {filteredAssets.length === limit && (
            <div className="flex justify-center gap-2 mt-6">
              <button
                onClick={() => setCurrentPage(p => p - 1)}
                disabled={currentPage === 1}
                className="btn-secondary"
              >
                <ChevronLeft className="w-4 h-4" />
              </button>
              <span className="flex items-center px-4 text-surface-600">
                עמוד {currentPage}
              </span>
              <button
                onClick={() => setCurrentPage(p => p + 1)}
                className="btn-secondary"
              >
                <ChevronRight className="w-4 h-4" />
              </button>
            </div>
          )}
        </>
      )}
    </div>
  )
}