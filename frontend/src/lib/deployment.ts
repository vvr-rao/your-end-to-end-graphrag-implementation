import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api, getApiBase, getBearer, ingestion } from "../api/client";
import { onRender } from "../components/LoadingSpinner";

export interface Deployment {
  /** "render": CHAT is hosted, INGESTION does not exist there. */
  kind: "local" | "render";
  /** The INGESTION service answers (local installs that run it). */
  ingestion: boolean;
  /** CHAT accepted the stored token (false: refused, null: not known yet). */
  tokenOk: boolean | null;
  chatReachable: boolean;
  loading: boolean;
}

/** Where this UI runs. The INGESTION tab is shown only when the INGESTION
 * service answers and CHAT is not on Render. */
/** Sent when Settings saves the token or an address: the header asks again at once
 * (the preset choice then opens right after the token is accepted). */
export const CONNECTION_CHANGED = "yegi:connection";

export function useDeployment(): Deployment {
  const [, setTick] = useState(0);
  useEffect(() => {
    const again = () => setTick((t) => t + 1);
    window.addEventListener(CONNECTION_CHANGED, again);
    window.addEventListener("storage", again);
    return () => {
      window.removeEventListener(CONNECTION_CHANGED, again);
      window.removeEventListener("storage", again);
    };
  }, []);
  const bearer = getBearer();
  const chat = useQuery({
    queryKey: ["auth-check", getApiBase(), bearer],
    queryFn: () => api.authCheck(),
    enabled: !!bearer,
    retry: false,
    staleTime: 60_000,
  });
  const renderByAddress = onRender(getApiBase());
  const kind = chat.data?.deployment ?? (renderByAddress ? "render" : "local");
  const ing = useQuery({
    queryKey: ["ingestion-health"],
    queryFn: () => ingestion.health(),
    enabled: kind === "local",
    retry: false,
    staleTime: 10_000,
    // Asked again, so the header follows INGESTION being stopped or started.
    refetchInterval: 15_000,
    refetchOnWindowFocus: true,
  });
  const refused = chat.error && (chat.error as Error).name === "UnauthorizedError";
  return {
    kind,
    // After a failed check react-query keeps the last good answer in `data`: only
    // a check that succeeded now counts.
    ingestion: kind === "local" && ing.status === "success" && ing.data?.status === "ok",
    tokenOk: !bearer ? null : chat.data ? true : refused ? false : null,
    chatReachable: !!chat.data || !!refused,
    loading: chat.isLoading || ing.isLoading,
  };
}
