import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// strictPort: the local service and the verifier only allow the origin http://localhost:5173 (and 127.0.0.1:5173).
export default defineConfig({
  plugins: [react()],
  server: { host: 'localhost', port: 5173, strictPort: true },
  test: { environment: 'jsdom', globals: true, setupFiles: './src/test/setup.js' },
})
