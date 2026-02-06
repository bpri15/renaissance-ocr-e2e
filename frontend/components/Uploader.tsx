"use client";

import { useEffect, useState } from "react";

type Props = {
  onUpload: (file: File) => void;
  loading: boolean;
};

export default function Uploader({ onUpload, loading }: Props) {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);

  useEffect(() => {
    if (!file) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  return (
    <div>
      <h2>Image</h2>
      <input
        type="file"
        accept="image/*"
        onChange={(event) => setFile(event.target.files?.[0] || null)}
      />
      {previewUrl ? (
        <img
          src={previewUrl}
          alt="Preview"
          style={{ maxWidth: "100%", borderRadius: 12, marginBottom: 12 }}
        />
      ) : (
        <div className="status">Preview will appear here</div>
      )}
      <button onClick={() => file && onUpload(file)} disabled={!file || loading}>
        {loading ? "Processing..." : "Run OCR"}
      </button>
      <div className="status">{file ? `Selected: ${file.name}` : "No file selected"}</div>
    </div>
  );
}
