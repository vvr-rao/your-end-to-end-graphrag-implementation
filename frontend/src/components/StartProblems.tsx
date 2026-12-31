import { AlertTriangle } from "lucide-react";
import { getApiBase, getIngestionBase } from "../api/client";
import type { Deployment } from "../lib/deployment";

function Problem({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div role="alert" className="card border-rose-300 bg-rose-50 text-sm text-stone-800 mb-4 space-y-2">
      <p className="font-semibold flex items-center gap-2 text-rose-800">
        <AlertTriangle className="h-4 w-4" /> {title}
      </p>
      {children}
    </div>
  );
}

/** What to run when a service on this computer gives no answer at all. */
export function NoAnswer({ service, address }: { service: "chat" | "ingestion"; address: string }) {
  return (
    <>
      <p>
        Nothing answers at {address}. It is still starting, it is stopped, or its port is used by something else (for
        example a second copy of YEGI). In a terminal, in the YEGI folder:
      </p>
      <ul className="list-disc pl-5 space-y-1">
        <li>
          <code>docker compose up -d</code> starts it. &quot;port is already allocated&quot; means that the port is in use.
        </li>
        <li>
          <code>python3 scripts/setup.py</code> says which program or YEGI folder uses the port, and what to do.
        </li>
        <li>
          <code>docker compose logs {service}</code> shows why it stopped.
        </li>
      </ul>
    </>
  );
}

/** Above every page: why CHAT or INGESTION is not there, and what to run. */
export function StartProblems({ d }: { d: Deployment }) {
  const render = d.kind === "render";
  // INGESTION without an answer is the normal CHAT-only setup: only its page says so.
  const two = !!d.chatStack && !!d.ingestionStack && d.chatStack !== d.ingestionStack;
  return (
    <>
      {d.chatDown !== null && (
        <Problem title="CHAT is not running">
          {d.chatDown ? (
            <p className="whitespace-pre-wrap">{d.chatDown}</p>
          ) : render ? (
            <p>
              Nothing answers at {getApiBase()}. A free Render service sleeps when it is not used and needs about a minute
              to wake. If it stays like this, look at the backend&apos;s Logs on Render: it says why it did not start.
            </p>
          ) : (
            <NoAnswer service="chat" address={getApiBase()} />
          )}
        </Problem>
      )}
      {!!d.ingestionDown && (
        <Problem title="INGESTION is not running">
          <p className="whitespace-pre-wrap">{d.ingestionDown}</p>
        </Problem>
      )}
      {d.chatDown === null && d.missingKeys.length > 0 && (
        <Problem title={`CHAT cannot answer questions yet: ${d.missingKeys.join(", ")} is not set`}>
          {render ? (
            <p>On Render, open the backend service, Environment, and add it there. Render then restarts the service.</p>
          ) : (
            <p>
              Put it in <code>.env</code> in the YEGI folder (never here), then run <code>docker compose up -d</code>.
            </p>
          )}
        </Problem>
      )}
      {two && (
        <Problem title="Two copies of YEGI are running">
          <p>
            CHAT ({getApiBase()}) belongs to &quot;{d.chatStack}&quot; and INGESTION ({getIngestionBase()}) to &quot;
            {d.ingestionStack}&quot;. Stop the one you do not want: <code>docker compose -p {d.chatStack} stop</code> or{" "}
            <code>docker compose -p {d.ingestionStack} stop</code> (its data is kept). Then run{" "}
            <code>docker compose up -d</code> in the other one&apos;s folder.
          </p>
        </Problem>
      )}
      {d.tokenOk === false && !!d.chatStack && (
        <Problem title="The token was refused">
          <p>
            This CHAT belongs to the YEGI copy &quot;{d.chatStack}&quot;. Use the <code>BEARER_TOKEN</code> from the{" "}
            <code>.env</code> in that copy&apos;s folder. If you changed <code>.env</code>, run{" "}
            <code>docker compose up -d</code> there first.
          </p>
        </Problem>
      )}
    </>
  );
}
