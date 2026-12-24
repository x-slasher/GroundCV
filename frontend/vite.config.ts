import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The app is served by the GroundCV server on 127.0.0.1:8080. In development the dev server
// forwards /api there. The server accepts requests only from the address they were sent to, so
// the browser's own Host header is passed on unchanged.
export default defineConfig({
  plugins: [react()],
  server: { host: "127.0.0.1", proxy: { "/api": { target: "http://127.0.0.1:8080", changeOrigin: false } } },
  // Two pages: the chat at / and "My data" at /my-data/, which opens in its own tab.
  build: { rolldownOptions: { input: ["index.html", "my-data/index.html"] } },
  test: { environment: "jsdom", globals: true },
});
