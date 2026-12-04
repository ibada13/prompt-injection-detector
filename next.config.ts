import type { NextConfig } from "next";

const BASE_PATH = process.env.PAGES_BASE_PATH || "/prompt-injection-detector";

const nextConfig: NextConfig = {
  output: "export",
  basePath: BASE_PATH,
  trailingSlash: true,

  env: {
    NEXT_PUBLIC_BASE_PATH: BASE_PATH,
  },

  images: {
    unoptimized: true,
  },

  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;