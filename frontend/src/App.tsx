import { Navigate, Route, Routes } from "react-router-dom";
import { Layout } from "./components/Layout";
import { AuthGate } from "./components/AuthGate";
import { AskPage } from "./pages/AskPage";
import { ConversationsPage } from "./pages/ConversationsPage";
import { ConversationPage } from "./pages/ConversationPage";
import { RunsPage } from "./pages/ingest/RunsPage";
import { NewRunPage } from "./pages/ingest/NewRunPage";
import { RunPage } from "./pages/ingest/RunPage";
import { DocumentsPage } from "./pages/ingest/DocumentsPage";
import { TablesPage } from "./pages/ingest/TablesPage";
import { useDeployment } from "./lib/deployment";

/** INGESTION pages exist only where its service answers. */
function IngestionOnly({ children }: { children: React.ReactNode }) {
  const d = useDeployment();
  if (d.loading) return <p className="text-sm text-stone-500">Loading…</p>;
  if (!d.ingestion) {
    return (
      <div className="card max-w-xl text-sm text-stone-700">
        {d.kind === "render"
          ? "INGESTION does not run on Render: build the graph on your own computer, then move it."
          : "The INGESTION service does not answer here (CHAT only, or not started). Start it with docker compose up -d, or check its address in Settings."}
      </div>
    );
  }
  return <AuthGate>{children}</AuthGate>;
}

function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Navigate to="/ask" replace />} />
        <Route path="/ask" element={<AuthGate><AskPage /></AuthGate>} />
        <Route path="/conversations" element={<AuthGate><ConversationsPage /></AuthGate>} />
        <Route path="/conversations/:iri" element={<AuthGate><ConversationPage /></AuthGate>} />
        <Route path="/ingest" element={<IngestionOnly><RunsPage /></IngestionOnly>} />
        <Route path="/ingest/new" element={<IngestionOnly><NewRunPage /></IngestionOnly>} />
        <Route path="/ingest/runs/:id" element={<IngestionOnly><RunPage /></IngestionOnly>} />
        <Route path="/ingest/documents" element={<IngestionOnly><DocumentsPage /></IngestionOnly>} />
        <Route path="/ingest/tables" element={<IngestionOnly><TablesPage /></IngestionOnly>} />
        <Route path="/settings" element={<Navigate to="/ask" replace />} />
        <Route path="*" element={<Navigate to="/ask" replace />} />
      </Route>
    </Routes>
  );
}

export default App;
