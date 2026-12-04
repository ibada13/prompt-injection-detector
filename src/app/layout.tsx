import type { Metadata } from "next";

import "./globals.css";


export const metadata: Metadata = {
  title: "Troy",
  description:
    "Troy detects prompt injections locally before they reach AI models, helping keep your conversations and AI interactions secure.",
};

import { GeistSerif } from "geist/font/serif";


export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      className={`${GeistSerif.className}  h-full antialiased`}
    >
      <body className="min-h-full flex flex-col">{children}</body>
    </html>
  );
}
