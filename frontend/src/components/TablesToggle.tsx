import { useEffect, useState } from "react";

const KEY = "graphrag.useStructuredData";

/** The "use data tables" choice, remembered in this browser. Sent with every
 * question as `use_structured_data` (true / false), so it overrides the
 * server's `qa.use_structured_data` default either way. */
export function useTablesPreference(): [boolean, (v: boolean) => void] {
  const [on, setOn] = useState<boolean>(() => {
    try {
      return localStorage.getItem(KEY) === "true";
    } catch {
      return false;
    }
  });
  useEffect(() => {
    try {
      localStorage.setItem(KEY, on ? "true" : "false");
    } catch {
      /* private mode: keep the choice for this page only */
    }
  }, [on]);
  return [on, setOn];
}

export function TablesToggle({
  value,
  onChange,
}: {
  value: boolean;
  onChange: (v: boolean) => void;
}) {
  return (
    <label
      className="inline-flex items-center gap-2 text-sm text-stone-700 select-none"
      title="Also answer from the loaded data tables (runs stored SQL queries). Slower and costs more per question."
    >
      <input
        type="checkbox"
        checked={value}
        onChange={(e) => onChange(e.target.checked)}
        className="h-4 w-4 accent-emerald-600"
      />
      Use data tables
    </label>
  );
}
