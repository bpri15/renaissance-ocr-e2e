"use client";

type Toast = {
  id: string;
  message: string;
  type?: "info" | "success" | "error";
};

type Props = {
  toasts: Toast[];
};

const COLORS: Record<string, string> = {
  info: "#2f2a25",
  success: "#1f6f3f",
  error: "#8b2b2b"
};

export default function Toasts({ toasts }: Props) {
  return (
    <div
      style={{
        position: "fixed",
        right: 20,
        bottom: 20,
        display: "flex",
        flexDirection: "column",
        gap: 10,
        zIndex: 50
      }}
    >
      {toasts.map((toast) => (
        <div
          key={toast.id}
          style={{
            background: "#fff",
            border: "1px solid #e3d8c7",
            borderLeft: `6px solid ${COLORS[toast.type || "info"]}`,
            padding: "10px 12px",
            borderRadius: 10,
            boxShadow: "0 8px 20px rgba(31, 26, 23, 0.12)",
            minWidth: 220
          }}
        >
          <div style={{ fontSize: 14 }}>{toast.message}</div>
        </div>
      ))}
    </div>
  );
}
