/** Shown with an answer the backend could not save. The answer is complete. */
export function NotSaved({ problem }: { problem: string | null }) {
  if (!problem) return null;
  return (
    <div
      role="status"
      className="mb-3 rounded border border-amber-300 bg-amber-50 px-3 py-2 text-sm text-amber-900"
    >
      {problem}
    </div>
  );
}
