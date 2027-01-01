import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

// The app is served by the GroundCV server on 127.0.0.1, port 8080 unless GROUNDCV_API_PORT says
// otherwise. In development the dev server forwards /api there. The server accepts requests only
// from the address they were sent to, so the browser's own Host header is passed on unchanged.
export default defineConfig(({ mode }) => {
  const port = loadEnv(mode, ".", "GROUNDCV_API_").GROUNDCV_API_PORT || "8080";
  return {
    plugins: [react()],
    server: { host: "127.0.0.1", proxy: { "/api": { target: `http://127.0.0.1:${port}`, changeOrigin: false } } },
    // Two pages: the chat at / and "My data" at /my-data/, which opens in its own tab.
    build: { rolldownOptions: { input: ["index.html", "my-data/index.html"] } },
    test: { environment: "jsdom", globals: true },
  };
});
