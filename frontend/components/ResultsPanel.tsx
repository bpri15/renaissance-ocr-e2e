"use client";

type Props = {
  rawText: string;
  normalizedText: string;
  finalText: string;
  status: string | null;
};

export default function ResultsPanel({ rawText, normalizedText, finalText, status }: Props) {
  return (
    <div className="panel">
      <h2>OCR output</h2>
      <div className="status">{status || "Awaiting upload"}</div>
      <h3>Raw text</h3>
      <pre style={{ whiteSpace: "pre-wrap" }}>{rawText || "(empty)"}</pre>
      <h3>Normalized</h3>
      <pre style={{ whiteSpace: "pre-wrap" }}>{normalizedText || "(empty)"}</pre>
      <h3>Final</h3>
      <pre style={{ whiteSpace: "pre-wrap" }}>{finalText || "(empty)"}</pre>
    </div>
  );
}
