import { useEffect, useRef, useState } from "react";
import Avatar from "@cloudscape-design/chat-components/avatar";
import ChatBubble from "@cloudscape-design/chat-components/chat-bubble";
import Alert from "@cloudscape-design/components/alert";
import Box from "@cloudscape-design/components/box";
import Button from "@cloudscape-design/components/button";
import Container from "@cloudscape-design/components/container";
import ExpandableSection from "@cloudscape-design/components/expandable-section";
import Header from "@cloudscape-design/components/header";
import PromptInput from "@cloudscape-design/components/prompt-input";
import SpaceBetween from "@cloudscape-design/components/space-between";
import StatusIndicator from "@cloudscape-design/components/status-indicator";
import { api } from "../api/client";
import type { ChatMessage } from "../api/types";
import { phaseLabel } from "./labels";

// A conversation with the robot's agent (strands-robots on Amazon Bedrock) while the simulation runs.
// Operator messages go to the API, the runner delivers them to the control stack, and the agent's replies and every
// tool call it makes come back the same way. The agent only ever sees what the robot senses.

function short(v: unknown, n = 160): string {
  const s = typeof v === "string" ? v : JSON.stringify(v);
  return s && s.length > n ? `${s.slice(0, n)}…` : s ?? "";
}

function ToolCall({ call, result }: { call: ChatMessage; result?: ChatMessage }) {
  const ok = result?.status !== "error";
  return (
    <ExpandableSection variant="footer"
      headerText={`${call.tool}(${short(call.args, 80)})${result ? (ok ? " ✓" : " ✗") : " …"}`}>
      <Box variant="code" fontSize="body-s">{result ? short(result.text, 1500) : "running…"}</Box>
    </ExpandableSection>
  );
}

export default function ChatPanel({ runId, active }: { runId: string; active: boolean }) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [ready, setReady] = useState(false);
  const [phase, setPhase] = useState<string | undefined>();
  const [text, setText] = useState("");
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const last = useRef<string | undefined>(undefined);
  const bottom = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let stop = false;
    last.current = undefined;
    setMessages([]);
    const tick = () =>
      api.chat(runId, last.current).then((c) => {
        if (stop) return;
        setReady(c.agentReady);
        setPhase(c.phase);
        if (c.messages.length) {
          last.current = c.messages[c.messages.length - 1].itemId;
          setMessages((prev) => {
            const seen = new Set(prev.map((m) => m.itemId));
            return [...prev, ...c.messages.filter((m) => !seen.has(m.itemId))];
          });
        }
      }).catch(() => undefined);
    void tick();
    const t = setInterval(tick, active ? 2000 : 15000);
    return () => { stop = true; clearInterval(t); };
  }, [runId, active]);

  // block body: newer browsers return a Promise from scrollIntoView, which React would take for a clean-up function
  useEffect(() => {
    bottom.current?.scrollIntoView({ block: "nearest" });
  }, [messages.length]);

  async function send(value: string) {
    const v = value.trim();
    if (!v) return;
    setSending(true);
    setError(null);
    try {
      const m = await api.sendChat(runId, v);
      setMessages((prev) => (prev.some((x) => x.itemId === m.itemId) ? prev : [...prev, m]));
      setText("");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSending(false);
    }
  }

  // pair tool calls with their results; everything else is a bubble
  const results = new Map<number, ChatMessage>();
  messages.forEach((m, i) => {
    if (m.role === "tool_result") {
      const j = messages.slice(0, i).map((x, k) => [x, k] as const).reverse()
        .find(([x, k]) => x.role === "tool_call" && x.tool === m.tool && !results.has(k));
      if (j) results.set(j[1], m);
    }
  });
  const waitingForAgent = messages.length > 0 && ["user", "tool_call", "tool_result"].includes(messages[messages.length - 1].role) && active;

  return (
    <Container
      header={
        <Header variant="h2"
          description="Talk to the robot's agent. It acts through the same tools a real robot would give it: its map's named places, its localisation, navigation and its camera."
          actions={active && <Button onClick={() => void send("/end")} disabled={sending}>End session</Button>}>
          Chat with the robot
        </Header>
      }
    >
      <SpaceBetween size="s">
        {!ready && active && (
          <StatusIndicator type="pending">
            {`The agent joins once the simulation and the control stack are up (${phaseLabel(phase) || "starting"}). You can already type; messages are queued.`}
          </StatusIndicator>
        )}
        <div role="log" aria-live="polite" style={{ maxHeight: 520, overflowY: "auto", display: "flex", flexDirection: "column", gap: 12 }}>
          {messages.length === 0 && <Box color="text-status-inactive">No messages yet.</Box>}
          {messages.map((m, i) => {
            if (m.role === "tool_result") return null;
            if (m.role === "tool_call") {
              return (
                <ChatBubble key={m.itemId} type="incoming" showLoadingBar={!results.has(i)} ariaLabel={`Tool call ${m.tool}`}
                  avatar={<Avatar ariaLabel="Robot" color="gen-ai" iconName="settings" tooltipText="tool call" />} hideAvatar>
                  <ToolCall call={m} result={results.get(i)} />
                </ChatBubble>
              );
            }
            if (m.role === "system") {
              return <Box key={m.itemId} variant="small" color="text-status-inactive" textAlign="center">{m.text}</Box>;
            }
            const mine = m.role === "user";
            return (
              <ChatBubble key={m.itemId} type={mine ? "outgoing" : "incoming"}
                ariaLabel={`${mine ? m.createdBy ?? "You" : "Robot"} says`}
                avatar={mine
                  ? <Avatar ariaLabel={m.createdBy ?? "You"} tooltipText={m.createdBy} initials={(m.createdBy ?? "U").slice(0, 2).toUpperCase()} />
                  : <Avatar ariaLabel="Robot agent" color="gen-ai" iconName="gen-ai" tooltipText="robot agent" />}>
                <span style={{ whiteSpace: "pre-wrap" }}>{m.text === "/end" ? "End the session." : m.text}</span>
                {mine && m.status === "pending" && <Box variant="small" color="text-status-inactive">queued</Box>}
              </ChatBubble>
            );
          })}
          {waitingForAgent && ready && (
            <ChatBubble type="incoming" showLoadingBar ariaLabel="Robot is working"
              avatar={<Avatar ariaLabel="Robot agent" color="gen-ai" iconName="gen-ai" loading />}>
              <Box color="text-status-inactive">working…</Box>
            </ChatBubble>
          )}
          <div ref={bottom} />
        </div>
        {error && <Alert type="error">{error}</Alert>}
        {active ? (
          <PromptInput value={text} onChange={({ detail }) => setText(detail.value)} onAction={({ detail }) => void send(detail.value)}
            placeholder="Tell the robot what to do, e.g. “drive to the loading bay and tell me what you see”"
            actionButtonIconName="send" actionButtonAriaLabel="Send message" disabled={sending} maxRows={4} />
        ) : (
          <Box color="text-status-inactive">The session has ended.</Box>
        )}
      </SpaceBetween>
    </Container>
  );
}
