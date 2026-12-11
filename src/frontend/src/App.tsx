import { BrowserRouter, Routes, Route } from 'react-router-dom'
import { Toaster } from '@/components/ui/Toaster'
import Layout from '@/components/Layout'
import Dashboard from '@/pages/Dashboard'
import TextToImage from '@/pages/TextToImage'
import Img2Img from '@/pages/Img2Img'
import UpscaleRestore from '@/pages/UpscaleRestore'
import EditImage from '@/pages/EditImage'
import SmartAIEdit from '@/pages/SmartAIEdit'
import TextToVideo from '@/pages/TextToVideo'
import ImageToVideo from '@/pages/ImageToVideo'
import StressTest from '@/pages/StressTest'
import Gallery from '@/pages/Gallery'
import Settings from '@/pages/Settings'

function App() {
  return (
    <BrowserRouter>
      <div className="min-h-screen bg-surface-50" dir="rtl">
        <Layout>
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/text-to-image" element={<TextToImage />} />
            <Route path="/img2img" element={<Img2Img />} />
            <Route path="/upscale-restore" element={<UpscaleRestore />} />
            <Route path="/edit-image" element={<EditImage />} />
            <Route path="/smart-ai-edit" element={<SmartAIEdit />} />
            <Route path="/text-to-video" element={<TextToVideo />} />
            <Route path="/image-to-video" element={<ImageToVideo />} />
            <Route path="/stress-test" element={<StressTest />} />
            <Route path="/gallery" element={<Gallery />} />
            <Route path="/settings" element={<Settings />} />
          </Routes>
        </Layout>
        <Toaster />
      </div>
    </BrowserRouter>
  )
}

export default App