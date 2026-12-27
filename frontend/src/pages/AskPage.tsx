import { useEffect, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { useNavigate } from "react-router-dom";
import { Send } from "lucide-react";
import { api } from "../api/client";
import { AnswerView } from "../components/AnswerView";
import { EvidenceList } from "../components/EvidenceList";
import { LoadingSpinner } from "../components/LoadingSpinner";
import { NotSaved } from "../components/NotSaved";
import { TablesToggle, useTablesPreference } from "../components/TablesToggle";
import type { Mode, TurnResponse } from "../api/types";
import { useChatDefaults } from "../lib/chatDefaults";

/** Asking a question creates a new conversation (so it shows up in
 * /conversations) and adds the first turn. */
export function AskPage() {
  const navigate = useNavigate();
  const [question, setQuestion] = useState("");
  const defaults = useChatDefaults();
  const [mode, setMode] = useState<Mode>("deep_research");
  useEffect(() => {
    if (defaults.mode) setMode(defaults.mode);
  }, [defaults.mode]);
  const [tables, setTables] = useTablesPreference();
  // A saved "Use data tables" setting applies to the next question at once (the
  // toggle can still change it for one question).
  useEffect(() => {
    if (defaults.tables !== null) setTables(defaults.tables);
  }, [defaults.tables, setTables]);
  const [result, setResult] = useState<TurnResponse | null>(null);

  const ask = useMutation({
    mutationFn: async (): Promise<TurnResponse> => {
      const conv = await api.startConversation(
        question.length > 60 ? question.slice(0, 57) + "..." : question,
      );
      return api.conversationTurn(conv.iri, {
        question,
        mode,
        ...defaults.request,
        use_structured_data: tables,
      });
    },
    onSuccess: (data) => setResult(data),
  });

  return (
    <div className="space-y-6">
      <form
        onSubmit={(e) => {
          e.preventDefault();
          if (!question.trim() || ask.isPending) return;
          setResult(null);
          ask.mutate();
        }}
        className="space-y-3"
      >
        <textarea
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask your knowledge graph anything..."
          rows={3}
          className="w-full rounded-lg border border-stone-300 bg-white px-4 py-3 text-stone-900 placeholder:text-stone-400 focus:outline-none focus:border-emerald-500 shadow-sm"
        />
        <div className="flex items-center gap-3">
          <select
            value={mode}
            onChange={(e) => setMode(e.target.value as Mode)}
            className="rounded border border-stone-300 bg-white px-3 py-2 text-sm text-stone-900"
          >
            <option value="deep_research">deep_research (default)</option>
            <option value="simple_qa">simple_qa</option>
          </select>
          <TablesToggle value={tables} onChange={setTables} />
          <button
            type="submit"
            disabled={ask.isPending || !question.trim()}
            className="ml-auto inline-flex items-center gap-2 rounded bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 px-4 py-2 text-sm font-medium text-white"
          >
            <Send className="h-4 w-4" /> Ask
          </button>
        </div>
      </form>

      {ask.isPending && (
        <div className="rounded-lg border border-stone-200 bg-white p-4 shadow-sm">
          <LoadingSpinner label="Retrieving + synthesizing..." />
        </div>
      )}
      {ask.isError && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 p-4 text-rose-700">
          {(ask.error as Error)?.message || "Request failed."}
        </div>
      )}
      {result && (
        <div className="rounded-lg border border-stone-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between text-xs text-stone-500 mb-3">
            <span>mode: {result.mode}</span>
            <span>
              ${result.cost_usd.toFixed(4)} · {result.wall_seconds.toFixed(1)}s
            </span>
          </div>
          <NotSaved problem={result.save_problem} />
          <AnswerView answer={result.answer} mode={result.mode} />
          <EvidenceList evidence={result.evidence} />
          <div className="mt-5 flex items-center gap-3 text-sm">
            <button
              className="text-emerald-700 hover:text-emerald-600 font-medium"
              onClick={() =>
                navigate(
                  `/conversations/${encodeURIComponent(
                    result.conversation_iri,
                  )}`,
                )
              }
            >
              Continue this thread →
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
