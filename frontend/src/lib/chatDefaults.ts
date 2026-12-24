import { useQuery } from "@tanstack/react-query";
import { api, getBearer } from "../api/client";
import type { Mode } from "../api/types";

/** The CHAT settings (Settings → Profile and CHAT) that shape a question. Empty
 * values are left out, so the server's own defaults apply. */
export function useChatDefaults(): {
  mode: Mode | null;
  request: { top_k?: number; hops?: number; max_cost_usd: number };
  tables: boolean | null;
  loaded: boolean;
} {
  const q = useQuery({ queryKey: ["chat-settings"], queryFn: api.chatSettings, enabled: !!getBearer(), retry: false, staleTime: 60_000 });
  const v = Object.fromEntries((q.data?.settings ?? []).map((s) => [s.key, s.value]));
  return {
    mode: (v["chat.mode"] as Mode) ?? null,
    request: {
      ...(typeof v["chat.top_k"] === "number" ? { top_k: v["chat.top_k"] as number } : {}),
      ...(typeof v["chat.hops"] === "number" ? { hops: v["chat.hops"] as number } : {}),
      max_cost_usd: typeof v["chat.max_cost_usd"] === "number" ? (v["chat.max_cost_usd"] as number) : 0.2,
    },
    tables: typeof v["chat.use_structured_data"] === "boolean" ? (v["chat.use_structured_data"] as boolean) : null,
    loaded: !q.isLoading,
  };
}
