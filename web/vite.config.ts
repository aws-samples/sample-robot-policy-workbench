import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { nodePolyfills } from "vite-plugin-node-polyfills";

// amazon-kinesis-video-streams-webrtc's SignalingClient extends Node's EventEmitter; polyfill only "events".
export default defineConfig({
  plugins: [react(), nodePolyfills({ include: ["events"], globals: { Buffer: false, global: false, process: false } })],
  base: "./",
  build: { outDir: "dist", sourcemap: false, chunkSizeWarningLimit: 2500 },
  server: { port: 5173 },
});
