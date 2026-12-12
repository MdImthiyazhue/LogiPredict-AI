import React, { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  Bot,
  Check,
  ChevronDown,
  Copy,
  Database,
  FileText,
  Gauge,
  Loader2,
  Package,
  Send,
  Square,
  Trash2,
  X,
} from 'lucide-react';
import { AnswerMarkdown } from '../components/assistant/AnswerMarkdown';
import { streamCopilot } from '../services/api';
import { ChatMessage, ChatResponse, CopilotEvent, CopilotStatus, DataReference } from '../types';

interface AssistantPageProps {
  status?: CopilotStatus | null;
  contextOrderId?: number | null;
  onClearContext: () => void;
  onNavigate: (tab: string, context?: any) => void;
}

interface LiveStep {
  id: string;
  label: string;
  state: 'running' | 'done' | 'failed';
}

const STORAGE_KEY = 'logipredict_conversation';

const STARTERS = [
  'Which shipping mode should I use for an order placed at 3pm?',
  'Why is every First Class order late?',
  'Compare delay rates by shipping mode',
  'Which shipments need review?',
  'What should I check before dispatching a high-value order?',
  'When should I not trust the prediction?',
];

const SOURCE_ICONS = { document: FileText, database: Database, shipment: Package, prediction: Gauge };

const loadConversation = (): ChatMessage[] => {
  try {
    const saved = JSON.parse(sessionStorage.getItem(STORAGE_KEY) ?? '[]');
    return Array.isArray(saved) ? saved : [];
  } catch {
    return [];
  }
};

const SourceCard: React.FC<{
  reference: DataReference;
  highlighted: boolean;
  onNavigate: AssistantPageProps['onNavigate'];
}> = ({ reference, highlighted, onNavigate }) => {
  const Icon = SOURCE_ICONS[reference.source_type];
  const orderId = reference.link?.startsWith('order:') ? Number(reference.link.slice(6)) : null;
  return (
    <li
      className={`rounded border p-2.5 text-xs transition-colors ${
        highlighted ? 'border-accent bg-accent-soft' : 'border-line bg-sunken'
      }`}
    >
      <div className="flex items-start gap-2">
        <span className="mt-px font-mono font-medium text-accent">{reference.number}</span>
        <Icon className="mt-0.5 h-3.5 w-3.5 shrink-0 text-ink-muted" />
        <div className="min-w-0">
          <p className="font-medium text-ink">{reference.title}</p>
          <p className="mt-0.5 line-clamp-3 break-words text-ink-muted">{reference.content}</p>
          {orderId !== null && (
            <button
              type="button"
              onClick={() => onNavigate('monitor', { orderId })}
              className="mt-1 font-medium text-accent hover:underline"
            >
              Open order
            </button>
          )}
          {reference.source_type === 'document' && <p className="mt-1 break-all text-ink-faint">{reference.link}</p>}
        </div>
      </div>
    </li>
  );
};

const Evidence: React.FC<{
  response: ChatResponse;
  selected: number | null;
  onNavigate: AssistantPageProps['onNavigate'];
}> = ({ response, selected, onNavigate }) => {
  const [showSteps, setShowSteps] = useState(false);
  return (
    <div className="mt-3 space-y-2.5 border-t border-line pt-3">
      {response.data_references.length > 0 && (
        <ul aria-label="Sources" className="grid grid-cols-1 gap-2 sm:grid-cols-2">
          {response.data_references.map((reference) => (
            <SourceCard
              key={reference.number}
              reference={reference}
              highlighted={selected === reference.number}
              onNavigate={onNavigate}
            />
          ))}
        </ul>
      )}
      {response.steps.length > 0 && (
        <div className="text-[11px] text-ink-muted">
          <button
            type="button"
            aria-expanded={showSteps}
            onClick={() => setShowSteps(!showSteps)}
            className="flex items-center gap-1 hover:text-ink"
          >
            <ChevronDown className={`h-3 w-3 transition-transform ${showSteps ? '' : '-rotate-90'}`} />
            How this was answered ({response.steps.length} {response.steps.length === 1 ? 'step' : 'steps'})
          </button>
          {showSteps && (
            <ol className="mt-2 space-y-1.5">
              {response.steps.map((step, index) => (
                <li key={index} className="rounded bg-sunken px-2.5 py-1.5">
                  <span className={step.ok ? 'text-ink' : 'text-risk-moderate'}>
                    {step.label}
                    {step.ok ? '' : ' (failed)'}
                  </span>
                  <span className="text-ink-faint"> · {step.duration_ms} ms</span>
                  <code className="mt-0.5 block whitespace-pre-wrap break-words text-[10px] text-ink-faint">
                    {step.sql ?? `${step.tool}(${JSON.stringify(step.args)})`}
                  </code>
                </li>
              ))}
            </ol>
          )}
        </div>
      )}
    </div>
  );
};

export const AssistantPage: React.FC<AssistantPageProps> = ({
  status,
  contextOrderId,
  onClearContext,
  onNavigate,
}) => {
  const [messages, setMessages] = useState<ChatMessage[]>(loadConversation);
  const [input, setInput] = useState('');
  const [busy, setBusy] = useState(false);
  const [steps, setSteps] = useState<LiveStep[]>([]);
  const [draft, setDraft] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [selected, setSelected] = useState<{ id: string; number: number } | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    try {
      sessionStorage.setItem(STORAGE_KEY, JSON.stringify(messages.slice(-40)));
    } catch {
      // The conversation is still usable when storage is blocked or full.
    }
  }, [messages]);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight });
  }, [messages, steps, draft]);

  // Leaving the page cancels the request on the server as well.
  useEffect(() => () => abortRef.current?.abort(), []);

  const handleEvent = (event: CopilotEvent) => {
    switch (event.type) {
      case 'tool_start':
        // Text before a tool call is the model thinking aloud, not part of the answer.
        setDraft('');
        setSteps((prev) => [...prev, { id: event.id, label: event.label, state: 'running' }]);
        break;
      case 'tool_end':
        setSteps((prev) =>
          prev.map((step) => (step.id === event.id ? { ...step, state: event.ok ? 'done' : 'failed' } : step))
        );
        break;
      case 'token':
        setDraft((prev) => prev + event.text);
        break;
      case 'reset':
        setDraft('');
        setSteps([]);
        break;
      case 'final':
        setMessages((prev) => [
          ...prev,
          { id: crypto.randomUUID(), role: 'assistant', content: event.response.reply, response: event.response },
        ]);
        break;
    }
  };

  const ask = async (text: string) => {
    const question = text.trim();
    if (!question || busy) return;

    const history = messages.slice(-8).map(({ role, content }) => ({ role, content }));
    setMessages((prev) => [...prev, { id: crypto.randomUUID(), role: 'user', content: question }]);
    setInput('');
    setBusy(true);
    setError(null);

    const controller = new AbortController();
    abortRef.current = controller;
    try {
      await streamCopilot(
        { message: question, history, context_order_id: contextOrderId },
        handleEvent,
        controller.signal
      );
    } catch (err) {
      if (!controller.signal.aborted) setError(err instanceof Error ? err.message : 'Something went wrong.');
    } finally {
      setBusy(false);
      setSteps([]);
      setDraft('');
      inputRef.current?.focus();
    }
  };

  const copy = async (message: ChatMessage) => {
    await navigator.clipboard.writeText(message.content);
    setCopiedId(message.id);
    setTimeout(() => setCopiedId(null), 2000);
  };

  const clear = () => {
    abortRef.current?.abort();
    setMessages([]);
    setError(null);
  };

  const last = messages[messages.length - 1];
  const suggestions = busy
    ? []
    : last?.response?.suggested_followups ??
      (contextOrderId ? ['What drives the risk of this order?', 'What if this order had used another shipping mode?'] : []);

  return (
    <div className="surface-card flex h-[calc(100vh-112px)] min-h-[480px] flex-col overflow-hidden">
      <div className="flex h-11 items-center justify-between gap-3 border-b border-line px-4">
        <div className="flex min-w-0 items-center gap-2 text-xs text-ink-muted">
          <span
            className={`h-1.5 w-1.5 shrink-0 rounded-full ${status?.mode === 'llm' ? 'bg-risk-low' : 'bg-risk-moderate'}`}
          />
          {status?.mode === 'llm' ? (
            <span className="truncate">
              {status.label} · {status.model}
            </span>
          ) : status ? (
            <span>
              Offline mode: answers quote data and documents directly.{' '}
              <button type="button" onClick={() => onNavigate('settings')} className="text-accent hover:underline">
                Connect a language model
              </button>
            </span>
          ) : (
            <span>Connecting…</span>
          )}
        </div>
        {messages.length > 0 && (
          <button
            type="button"
            onClick={clear}
            className="btn btn-ghost btn-sm shrink-0"
          >
            <Trash2 className="h-3.5 w-3.5" />
            Clear chat
          </button>
        )}
      </div>

      <div ref={scrollRef} className="flex-1 space-y-5 overflow-y-auto p-5">
        {messages.length === 0 && !busy && (
          <div className="mx-auto flex h-full max-w-2xl flex-col justify-center">
            <h2 className="text-lg font-semibold text-ink">Ask about your shipments</h2>
            <p className="mt-1 text-xs text-ink-muted">
              The assistant looks up orders, runs the delay model and searches your documents, then shows its sources.
            </p>
            <div className="mt-5 grid grid-cols-1 gap-2 sm:grid-cols-2">
              {STARTERS.map((question) => (
                <button
                  key={question}
                  type="button"
                  onClick={() => ask(question)}
                  className="rounded border border-line bg-surface px-3 py-2.5 text-left text-[13px] text-ink transition-colors hover:border-accent hover:bg-sunken"
                >
                  {question}
                </button>
              ))}
            </div>
          </div>
        )}

        {messages.map((message) =>
          message.role === 'user' ? (
            <div key={message.id} className="flex justify-end">
              <p className="max-w-[85%] whitespace-pre-wrap break-words rounded-md bg-accent px-3.5 py-2 text-[13px] leading-relaxed text-on-accent">
                {message.content}
              </p>
            </div>
          ) : (
            <div key={message.id} className="flex max-w-4xl gap-3">
              <Bot className="mt-3 h-4 w-4 shrink-0 text-ink-faint" />
              <div className="min-w-0 flex-1 rounded-md border border-line bg-surface p-4 text-[13px] leading-relaxed text-ink">
                {message.response?.notice && (
                  <p className="mb-3 flex items-start gap-2 rounded border border-risk-moderate/40 bg-risk-moderate/10 px-3 py-2 text-xs text-ink">
                    <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                    {message.response.notice}
                  </p>
                )}
                <AnswerMarkdown
                  text={message.content}
                  onCitation={(number) => setSelected({ id: message.id, number })}
                />
                {message.response && (
                  <Evidence
                    response={message.response}
                    selected={selected?.id === message.id ? selected.number : null}
                    onNavigate={onNavigate}
                  />
                )}
                <button
                  type="button"
                  onClick={() => copy(message)}
                  className="mt-3 flex items-center gap-1 text-[11px] text-ink-faint hover:text-ink-muted"
                >
                  {copiedId === message.id ? <Check className="h-3 w-3" /> : <Copy className="h-3 w-3" />}
                  {copiedId === message.id ? 'Copied' : 'Copy answer'}
                </button>
                {message.response?.model && (
                  <p className="mt-1 text-[10px] text-ink-faint">Written by {message.response.model}</p>
                )}
              </div>
            </div>
          )
        )}

        {busy && (
          <div className="flex max-w-4xl gap-3" aria-live="polite">
            <Bot className="mt-3 h-4 w-4 shrink-0 text-ink-faint" />
            <div className="min-w-0 flex-1 space-y-3 rounded-md border border-line bg-surface p-4 text-[13px] leading-relaxed text-ink">
              {steps.length === 0 && !draft && (
                <p className="flex items-center gap-2 text-ink-muted">
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-accent" />
                  Thinking
                </p>
              )}
              {steps.length > 0 && (
                <ul className="space-y-1 text-ink-muted">
                  {steps.map((step) => (
                    <li key={step.id} className="flex items-center gap-2">
                      {step.state === 'running' && <Loader2 className="h-3.5 w-3.5 animate-spin text-accent" />}
                      {step.state === 'done' && <Check className="h-3.5 w-3.5 text-risk-low" />}
                      {step.state === 'failed' && <X className="h-3.5 w-3.5 text-risk-moderate" />}
                      {step.label}
                    </li>
                  ))}
                </ul>
              )}
              {draft && <AnswerMarkdown text={draft} />}
            </div>
          </div>
        )}

        {error && (
          <p role="alert" className="flex items-center gap-2 rounded-md border border-risk-critical/40 bg-risk-critical/5 px-4 py-3 text-xs text-risk-critical">
            <AlertCircle className="h-4 w-4 shrink-0" />
            {error}
          </p>
        )}
      </div>

      <div className="space-y-2.5 border-t border-line p-4">
        {(suggestions.length > 0 || contextOrderId) && (
          <div className="flex flex-wrap items-center gap-2">
            {contextOrderId && (
              <span className="flex items-center gap-1.5 rounded border border-line bg-sunken py-1 pl-2 pr-1.5 font-mono text-2xs text-ink">
                <Package className="h-3 w-3" />
                Order #{contextOrderId}
                <button type="button" onClick={onClearContext} aria-label="Stop discussing this order" className="hover:text-ink">
                  <X className="h-3 w-3" />
                </button>
              </span>
            )}
            {suggestions.map((question) => (
              <button
                key={question}
                type="button"
                onClick={() => ask(question)}
                className="rounded border border-line bg-surface px-2.5 py-1 text-left text-xs text-ink-muted transition-colors hover:border-accent hover:text-ink"
              >
                {question}
              </button>
            ))}
          </div>
        )}
        <form
          onSubmit={(event) => {
            event.preventDefault();
            ask(input);
          }}
          className="flex items-center gap-2"
        >
          <input
            ref={inputRef}
            type="text"
            value={input}
            maxLength={4000}
            onChange={(event) => setInput(event.target.value)}
            aria-label="Ask the assistant"
            placeholder="Ask about an order, a delay rate, a shipping mode or a document"
            className="input-saas min-w-0 flex-1 py-2"
          />
          {busy ? (
            <button
              type="button"
              onClick={() => abortRef.current?.abort()}
              className="btn btn-secondary shrink-0"
            >
              <Square className="h-3 w-3" />
              Stop
            </button>
          ) : (
            <button
              type="submit"
              disabled={!input.trim()}
              className="btn btn-primary shrink-0"
            >
              <Send className="h-3.5 w-3.5" />
              Send
            </button>
          )}
        </form>
        <p className="text-[10px] text-ink-faint">
          Based on historical orders from 2015 to 2018 and your documents. There is no live carrier tracking.
        </p>
      </div>
    </div>
  );
};
