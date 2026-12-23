import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "tmkAI — Personal intelligence",
  description: "Your local personal intelligence workspace",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
