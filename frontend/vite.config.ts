import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, '.', '')
  const isPreview = mode === 'preview' || env.VITE_PREVIEW === '1'
  return {
    plugins: [react(), tailwindcss()],
    define: {
      'import.meta.env.VITE_PREVIEW': JSON.stringify(isPreview ? '1' : '0'),
    },
    build: {
      outDir: isPreview ? 'dist-preview' : 'dist',
    },
    server: {
      port: 5173,
      proxy: {
        '/health': 'http://127.0.0.1:8000',
        '/system': 'http://127.0.0.1:8000',
        '/search': 'http://127.0.0.1:8000',
        '/thumbnails': 'http://127.0.0.1:8000',
        '/api': 'http://127.0.0.1:8000',
      },
    },
  }
})
