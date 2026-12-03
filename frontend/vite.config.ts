import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The app is served by the GroundCV server on 127.0.0.1:8080. In development the dev server
// forwards /api there.
export default defineConfig({
  plugins: [react()],
  server: { host: "127.0.0.1", proxy: { "/api": "http://127.0.0.1:8080" } },
  test: { environment: "jsdom", globals: true },
});
