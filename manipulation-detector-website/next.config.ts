import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  ...(process.env.GITHUB_PAGES === "true"
    ? {
        basePath: "/manipulation-detector",
        output: "export" as const,
        trailingSlash: true,
      }
    : {}),
};

export default nextConfig;