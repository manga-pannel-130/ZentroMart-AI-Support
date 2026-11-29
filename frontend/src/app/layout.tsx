import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "ZentroMart — Shop intentionally",
  description: "A focused shopping assistant that shows matching products without unrelated recommendations.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className="dark">
      <body>{children}</body>
    </html>
  );
}
