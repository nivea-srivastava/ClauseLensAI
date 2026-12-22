import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import { QueryProvider } from "@/providers/QueryProvider";
import "./globals.css";

const geistSans = Geist({ variable: "--font-geist-sans", subsets: ["latin"] });
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });

export const metadata: Metadata = {
  title: "ClauseLens AI — Agentic Document Intelligence & Hybrid RAG",
  description:
    "Enterprise GenAI Workbench featuring Hybrid RAG (Dense + BM25 + RRF), Structured Risk Extraction, Multi-Doc Comparison, Prompt Injection Guardrails, Redis Semantic Cache & LLM-as-a-Judge Evals.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}>
      <body className="min-h-full bg-zinc-50 text-zinc-900 dark:bg-zinc-950 dark:text-zinc-50">
        <QueryProvider>{children}</QueryProvider>
      </body>
    </html>
  );
}
