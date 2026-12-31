import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link, NavLink, Outlet, useLocation } from "react-router-dom";
import { Database, FileText, History, ListChecks, MessageSquare, PlusCircle, Settings as SettingsIcon, Table2 } from "lucide-react";
import { SettingsDialog } from "./SettingsDialog";
import { useDeployment } from "../lib/deployment";
import { SettingsDialogContext } from "../lib/settingsDialog";
import { getBearer, ingestion } from "../api/client";
import { PresetChooser } from "./PresetKeys";
import { StartProblems } from "./StartProblems";

const navItem = "px-3 py-2 rounded text-sm flex items-center gap-2 hover:bg-stone-100 transition-colors";
const navActive = "bg-stone-200 text-stone-900";
const navInactive = "text-stone-500";
const tabBase = "px-4 py-2 text-sm font-semibold tracking-wide border-b-2";

function Item({ to, icon, label }: { to: string; icon: JSX.Element; label: string }) {
  return (
    <NavLink to={to} end={to === "/ingest"} className={({ isActive }) => `${navItem} ${isActive ? navActive : navInactive}`}>
      {icon} {label}
    </NavLink>
  );
}

/** Two tabs from one codebase: CHAT everywhere, INGESTION only where its service
 * runs (never on Render, never in the chat-only profile). */
export function Layout() {
  const [settingsOpen, setSettingsOpen] = useState(false);
  const deployment = useDeployment();
  const location = useLocation();
  const inIngestion = location.pathname.startsWith("/ingest");
  // First visit with INGESTION: a model preset is chosen (and confirmed) before anything else.
  const presets = useQuery({
    queryKey: ["presets"],
    queryFn: ingestion.presets,
    enabled: deployment.ingestion && deployment.tokenOk === true,
    retry: false,
  });
  const [presetDone, setPresetDone] = useState(false);
  const choosePreset = !presetDone && !!presets.data && !presets.data.chosen;
  return (
    <SettingsDialogContext.Provider value={{ open: () => setSettingsOpen(true) }}>
      <div className="min-h-screen bg-stone-100 text-stone-900">
        <header className="border-b border-stone-200 bg-white">
          <div className="max-w-6xl mx-auto px-4 pt-3 flex items-center gap-6">
            <Link to="/ask" className="text-lg font-semibold tracking-tight pb-3">
              Your End-to-End GraphRAG
            </Link>
            <nav className="flex items-end self-end" aria-label="Tabs">
              <Link
                to="/ask"
                className={`${tabBase} ${!inIngestion ? "border-emerald-600 text-stone-900" : "border-transparent text-stone-500"}`}
              >
                CHAT
              </Link>
              {deployment.ingestion && (
                <Link
                  to="/ingest"
                  className={`${tabBase} ${inIngestion ? "border-emerald-600 text-stone-900" : "border-transparent text-stone-500"}`}
                >
                  INGESTION
                </Link>
              )}
            </nav>
            <button
              onClick={() => setSettingsOpen(true)}
              className={`${navItem} ml-auto mb-2 ${deployment.tokenOk === false || !getBearer() ? "text-rose-700" : navInactive}`}
            >
              <SettingsIcon className="h-4 w-4" /> Settings
              {deployment.tokenOk === false && <span className="text-xs">(token refused)</span>}
            </button>
          </div>
          <div className="max-w-6xl mx-auto px-4 py-2 flex items-center gap-1 border-t border-stone-100">
            {inIngestion ? (
              <>
                <Item to="/ingest" icon={<ListChecks className="h-4 w-4" />} label="Runs" />
                <Item to="/ingest/new" icon={<PlusCircle className="h-4 w-4" />} label="New run" />
                <Item to="/ingest/documents" icon={<FileText className="h-4 w-4" />} label="Documents" />
                <Item to="/ingest/tables" icon={<Table2 className="h-4 w-4" />} label="Data tables" />
              </>
            ) : (
              <>
                <Item to="/ask" icon={<MessageSquare className="h-4 w-4" />} label="Ask" />
                <Item to="/conversations" icon={<History className="h-4 w-4" />} label="History" />
              </>
            )}
            <span className="ml-auto text-xs text-stone-400 flex items-center gap-1">
              <Database className="h-3 w-3" />
              {deployment.kind === "render" ? "CHAT on Render" : deployment.ingestion ? "this computer" : deployment.chatDown !== null ? "not running" : "CHAT only"}
            </span>
          </div>
        </header>
        <main className="max-w-6xl mx-auto px-4 py-6">
          <StartProblems d={deployment} />
          <Outlet />
        </main>
        {settingsOpen && <SettingsDialog onClose={() => setSettingsOpen(false)} />}
        {/* Right after the token is accepted, also over Settings. */}
        {choosePreset && <PresetChooser onDone={() => setPresetDone(true)} />}
      </div>
    </SettingsDialogContext.Provider>
  );
}
