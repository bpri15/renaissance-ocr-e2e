"use client";

import { useEffect, useState } from "react";
import Uploader from "../components/Uploader";
import TextEditor from "../components/TextEditor";
import Toasts from "../components/Toast";
import { ocr as runOcr, saveCorrection, download, healthCheck, BASE_URL, type OcrResponse } from "../lib/api";

export default function HomePage() {
  const [ocrResult, setOcrResult] = useState<OcrResponse | null>(null);
  const [status, setStatus] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [imageId, setImageId] = useState<string | null>(null);
  const [state, setState] = useState<"idle" | "loading" | "done" | "error">("idle");
  const [correctedText, setCorrectedText] = useState("");
  const [savedImageId, setSavedImageId] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [health, setHealth] = useState<"ok" | "down" | "checking">("checking");
  const [activeTab, setActiveTab] = useState<"raw" | "normalized" | "corrected">("normalized");
  const [toasts, setToasts] = useState<Array<{ id: string; message: string; type?: "info" | "success" | "error" }>>(
    []
  );

  const pushToast = (message: string, type: "info" | "success" | "error" = "info") => {
    const id = `${Date.now()}-${Math.random().toString(16).slice(2)}`;
    setToasts((prev) => [...prev, { id, message, type }]);
    setTimeout(() => {
      setToasts((prev) => prev.filter((toast) => toast.id !== id));
    }, 3000);
  };

  const stableImageId = (file: File) => {
    const base = `${file.name}|${file.size}|${file.lastModified}`;
    let hash = 2166136261;
    for (let i = 0; i < base.length; i += 1) {
      hash ^= base.charCodeAt(i);
      hash = Math.imul(hash, 16777619);
    }
    return `img-${(hash >>> 0).toString(16)}`;
  };

  const handleUpload = async (file: File) => {
    setLoading(true);
    setState("loading");
    setStatus("Running OCR...");
    setErrorMessage(null);
    try {
      const result = await runOcr(file, false);
      setOcrResult(result);
      setImageId(stableImageId(file));
      setCorrectedText(result.final_text || "");
      setSavedImageId(null);
      setState("done");
      setStatus("OCR complete");
      pushToast("OCR complete", "success");
    } catch (err) {
      const message = err instanceof Error ? err.message : "OCR failed";
      setStatus(message);
      setErrorMessage(message);
      setState("error");
      pushToast("OCR failed", "error");
    } finally {
      setLoading(false);
    }
  };

  const handleSave = async (text: string) => {
    if (!ocrResult || !imageId) return;
    await saveCorrection({
      image_id: imageId,
      raw_text: ocrResult.raw_text,
      normalized_text: ocrResult.normalized_text,
      final_text: ocrResult.final_text,
      corrected_text: text,
      timestamp: new Date().toISOString()
    });
    setStatus("Correction saved");
    setSavedImageId(imageId);
    pushToast(`Saved ${imageId}`, "success");
  };

  const handleDownload = async () => {
    if (!ocrResult || !imageId) return;
    const blob = await download(imageId);
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${imageId}.json`;
    link.click();
    URL.revokeObjectURL(url);
    pushToast("Download started", "info");
  };

  const handleUseNormalized = () => {
    setCorrectedText(ocrResult?.normalized_text || "");
    pushToast("Loaded normalized text into editor", "info");
  };

  useEffect(() => {
    if (state === "idle") {
      setStatus("Idle");
    }
  }, [state]);

  useEffect(() => {
    let cancelled = false;
    const run = async () => {
      setHealth("checking");
      const ok = await healthCheck();
      if (!cancelled) {
        setHealth(ok ? "ok" : "down");
      }
    };
    run();
    const interval = setInterval(run, 10000);
    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, []);

  return (
    <main>
      <div className="statusBar">
        <div>
          Backend:{" "}
          <span className={`badge ${health === "ok" ? "ok" : health === "down" ? "down" : "checking"}`}>
            {health}
          </span>
          <span className="status"> URL: {BASE_URL}</span>
        </div>
        <div className="status">State: {state}</div>
      </div>
      <h1>Renaissance OCR Annotation</h1>
      <p>Upload an image, review OCR output, correct text, and save/download results.</p>
      {errorMessage && <div className="error">{errorMessage}</div>}
      <div className="grid">
        <div className="panel">
          <Uploader onUpload={handleUpload} loading={loading} />
        </div>
        <div className="panel">
          <div className="tabs">
            <button
              className={activeTab === "raw" ? "tab active" : "tab"}
              onClick={() => setActiveTab("raw")}
            >
              Raw OCR
            </button>
            <button
              className={activeTab === "normalized" ? "tab active" : "tab"}
              onClick={() => setActiveTab("normalized")}
            >
              Normalized OCR
            </button>
            <button
              className={activeTab === "corrected" ? "tab active" : "tab"}
              onClick={() => setActiveTab("corrected")}
            >
              Corrected text
            </button>
          </div>
          <div style={{ marginTop: 12 }}>
            {loading && <div className="spinner" />}
            {activeTab === "raw" && (
              <pre style={{ whiteSpace: "pre-wrap", minHeight: 220 }}>
            {ocrResult?.raw_text || "(empty)"}
              </pre>
            )}
            {activeTab === "normalized" && (
              <pre style={{ whiteSpace: "pre-wrap", minHeight: 220 }}>
            {ocrResult?.normalized_text || "(empty)"}
              </pre>
            )}
            {activeTab === "corrected" && (
              <TextEditor
                value={correctedText}
                onChange={setCorrectedText}
                onSave={async () => {
                  await handleSave(correctedText);
                }}
                onDownload={handleDownload}
                onUseNormalized={handleUseNormalized}
                downloadEnabled={Boolean(savedImageId && savedImageId === imageId)}
                disabled={!ocrResult}
              />
            )}
          </div>
        </div>
      </div>
      <div className="status" style={{ marginTop: 12 }}>
        {status}
        {savedImageId ? ` · Saved: ${savedImageId}` : ""}
      </div>
      <Toasts toasts={toasts} />
    </main>
  );
}
