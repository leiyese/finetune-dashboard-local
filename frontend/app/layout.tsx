import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Fine-Tune Dashboard Local",
  description: "Local macOS dashboard for LLM fine-tuning control and history replay.",
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
