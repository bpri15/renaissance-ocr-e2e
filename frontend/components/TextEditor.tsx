"use client";

import { useState } from "react";

type Props = {
  value: string;
  onChange: (text: string) => void;
  onSave: () => Promise<void>;
  onDownload: () => Promise<void>;
  onUseNormalized: () => void;
  downloadEnabled: boolean;
  disabled?: boolean;
};

export default function TextEditor({
  value,
  onChange,
  onSave,
  onDownload,
  onUseNormalized,
  downloadEnabled,
  disabled
}: Props) {
  const [saving, setSaving] = useState(false);

  const handleSave = async () => {
    setSaving(true);
    try {
      await onSave();
    } finally {
      setSaving(false);
    }
  };

  return (
    <div>
      <textarea
        value={value}
        onChange={(event) => onChange(event.target.value)}
        placeholder="Edit OCR text here..."
        disabled={disabled}
      />
      <div style={{ display: "flex", gap: 12, marginTop: 12, flexWrap: "wrap" }}>
        <button className="secondary" onClick={onUseNormalized} disabled={disabled}>
          Use Normalized as starting text
        </button>
        <button onClick={handleSave} disabled={disabled || saving}>
          {saving ? "Saving..." : "Save correction"}
        </button>
        <button className="secondary" onClick={onDownload} disabled={!downloadEnabled}>
          Download JSON
        </button>
      </div>
    </div>
  );
}
