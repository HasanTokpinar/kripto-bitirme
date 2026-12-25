import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// GitHub Pages adresi: https://hasantokpinar.github.io/kripto-bitirme/  -> base bu yol olmalı
export default defineConfig({
  plugins: [react()],
  base: "/kripto-bitirme/",
  server: { port: 5173, strictPort: true },   // CORS'ta izin verilen adres: http://localhost:5173
});
