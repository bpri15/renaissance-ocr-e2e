export const BASE_URL = process.env.NEXT_PUBLIC_BACKEND_URL || "http://localhost:8000";

export type OcrResponse = {
  raw_text: string;
  normalized_text: string;
  final_text: string;
};

export type SavePayload = {
  image_id: string;
  raw_text: string;
  normalized_text: string;
  final_text: string;
  corrected_text: string;
  timestamp?: string;
};

export async function healthCheck(): Promise<boolean> {
  try {
    const res = await fetch(`${BASE_URL}/health`);
    return res.ok;
  } catch {
    return false;
  }
}

export async function ocr(file: File, useLLM = false): Promise<OcrResponse> {
  const form = new FormData();
  form.append("file", file);

  const res = await fetch(`${BASE_URL}/ocr?use_llm=${useLLM}`, {
    method: "POST",
    body: form
  });

  if (!res.ok) {
    const detail = await res.text();
    throw new Error(detail || "OCR failed");
  }

  return res.json();
}

export async function saveCorrection(payload: SavePayload) {
  const res = await fetch(`${BASE_URL}/save`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });

  if (!res.ok) {
    const detail = await res.text();
    throw new Error(detail || "Save failed");
  }

  return res.json();
}

export async function download(imageId: string): Promise<Blob> {
  const res = await fetch(`${BASE_URL}/download/${imageId}`);
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(detail || "Download failed");
  }
  return res.blob();
}
