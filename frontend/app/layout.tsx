import "./globals.css";
import type { ReactNode } from "react";

export const metadata = {
  title: "Renaissance OCR E2E",
  description: "OCR annotation MVP"
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
