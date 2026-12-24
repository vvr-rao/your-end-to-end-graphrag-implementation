import { useEffect, useState } from "react";
import { Loader2 } from "lucide-react";
import { getApiBase } from "../api/client";

/** True when the backend is hosted on Render, whose free plan sleeps after
 * 15 minutes idle and takes 30-60 s to wake. */
export function onRender(apiBase: string): boolean {
  try {
    return new URL(apiBase).hostname.toLowerCase().endsWith(".onrender.com");
  } catch {
    return false;
  }
}

/** Shared spinner. After 5 s of waiting it explains the wait: on Render, the
 * free plan's cold start; anywhere else (your own computer), that answers can
 * take up to a minute. */
export function LoadingSpinner({ label = "Loading..." }: { label?: string }) {
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    const t = setTimeout(() => setSlow(true), 5000);
    return () => clearTimeout(t);
  }, []);
  const message = onRender(getApiBase())
    ? "Waking up the backend — first request after idle can take 30-60s on Render Free tier..."
    : `${label} Answers can take up to a minute.`;
  return (
    <div className="flex items-center gap-3 text-stone-600">
      <Loader2 className="h-5 w-5 animate-spin" />
      <span>{slow ? message : label}</span>
    </div>
  );
}
