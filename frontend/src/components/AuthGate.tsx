import { useEffect } from "react";
import { getBearer } from "../api/client";
import { useSettingsDialog } from "../lib/settingsDialog";

/** Without a token, the Settings popup opens (there is no separate page). */
export function AuthGate({ children }: { children: React.ReactNode }) {
  const { open } = useSettingsDialog();
  const bearer = getBearer();
  useEffect(() => {
    if (!bearer) open();
  }, [bearer, open]);
  if (!bearer) {
    return (
      <div className="card max-w-xl">
        <p className="text-sm text-stone-700">
          Paste the shared token (<code>BEARER_TOKEN</code> in <code>.env</code>) in{" "}
          <button className="underline" onClick={open}>
            Settings
          </button>{" "}
          to start.
        </p>
      </div>
    );
  }
  return <>{children}</>;
}
