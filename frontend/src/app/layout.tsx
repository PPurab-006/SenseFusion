import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "SenseFusion · Epistemic Shield",
  description:
    "Degradation-Aware Evidential Conformal Fusion (DECF) real-time multimodal observability cockpit.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark h-full antialiased">
      <body className="min-h-full bg-[#000000] text-[#FAFAFA] selection:bg-emerald-500/20 selection:text-emerald-200">
        {children}
      </body>
    </html>
  );
}
