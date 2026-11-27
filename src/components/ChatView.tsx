import { useEffect, useRef, useState } from 'react';
import { RefreshCw, RotateCcw, Send } from 'lucide-react';
import type { ChatResponse, ChatTurn } from '../types';

interface ChatMessage extends ChatTurn {
  id: number;
  ts: number;
  meta?: Omit<ChatResponse, 'reply' | 'raw_generated_text' | 'formatted_prompt'>;
}

const SAMPLE_PROMPTS = [
  'function binarySearch(arr, target) {',
  'const sumArray = (values) =>',
  'Explain how sparse associative memory works in two sentences.',
  'Write an Express GET route that validates a query parameter.',
];

interface ChatViewProps {
  checkpoints: string[];
  onRefreshCheckpoints?: () => Promise<void> | void;
  layout?: 'split' | 'stacked';
}

export function ChatView({
  checkpoints,
  onRefreshCheckpoints,
  layout = 'split',
}: ChatViewProps) {
  const [selectedCheckpoint, setSelectedCheckpoint] = useState(
    checkpoints[0] ?? 'models/small_run/latest.kc'
  );
  const [promptMode, setPromptMode] = useState<'dialogue' | 'raw'>('dialogue');
  const [useInt8, setUseInt8] = useState(true);
  const [maxTokens, setMaxTokens] = useState(48);
  const [temperature, setTemperature] = useState(0.55);
  const [topK, setTopK] = useState(12);
  const [greedy, setGreedy] = useState(false);

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const nextIdRef = useRef(1);
  const scrollRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (checkpoints.length > 0 && !checkpoints.includes(selectedCheckpoint)) {
      setSelectedCheckpoint(checkpoints[0]);
    }
  }, [checkpoints, selectedCheckpoint]);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages.length, loading]);

  async function handleRefresh() {
    if (!onRefreshCheckpoints || refreshing) return;
    setRefreshing(true);
    try {
      await onRefreshCheckpoints();
    } finally {
      setRefreshing(false);
    }
  }

  async function sendMessage(overrideText?: string) {
    const content = (overrideText ?? input).trim();
    if (!content || loading) return;

    const userMsg: ChatMessage = {
      id: nextIdRef.current++,
      role: 'user',
      content,
      ts: Date.now(),
    };

    const nextHistory = [...messages, userMsg];
    setMessages(nextHistory);
    if (!overrideText) setInput('');
    setLoading(true);
    setError(null);

    try {
      const resp = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          messages: nextHistory.map((m) => ({ role: m.role, content: m.content })),
          checkpoint: selectedCheckpoint,
          promptMode,
          useInt8,
          maxTokens,
          temperature,
          topK,
          greedy,
        }),
      });
      const json = (await resp.json()) as ChatResponse & { error?: string };
      if (!resp.ok) {
        throw new Error(json.error || 'Local model inference failed');
      }

      const assistantMsg: ChatMessage = {
        id: nextIdRef.current++,
        role: 'assistant',
        content: json.reply,
        ts: Date.now(),
        meta: {
          checkpoint: json.checkpoint,
          precision: json.precision,
          prompt_token_count: json.prompt_token_count,
          prompt_char_count: json.prompt_char_count,
          generated_token_count: json.generated_token_count,
          elapsed_ms: json.elapsed_ms,
          tokens_per_sec: json.tokens_per_sec,
          ms_per_token: json.ms_per_token,
          peak_rss_mb: json.peak_rss_mb,
        },
      };
      setMessages((prev) => [...prev, assistantMsg]);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  }

  function handleReset() {
    setMessages([]);
    setError(null);
  }

  const hasCheckpoint = checkpoints.length > 0;
  const gridClass =
    layout === 'stacked'
      ? 'space-y-6'
      : 'grid grid-cols-1 lg:grid-cols-[300px_1fr] gap-6 items-start';

  return (
    <div className={gridClass}>
      <aside className="bg-white border border-slate-200 rounded-md p-5 space-y-5">
        <div className="flex items-start justify-between gap-2 pb-3 border-b border-slate-200">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Chat Model &amp; Sampling</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Pure `/api/chat` &amp; `/api/checkpoints` client for local C++20 RASM weights.
            </p>
          </div>
          <div className="flex items-center gap-1.5 shrink-0">
            {onRefreshCheckpoints && (
              <button
                type="button"
                onClick={() => void handleRefresh()}
                disabled={refreshing}
                className="inline-flex items-center gap-1 px-2 py-1 text-xs font-medium text-slate-700 hover:text-slate-900 border border-slate-200 rounded bg-slate-50 hover:bg-slate-100 whitespace-nowrap shrink-0"
                title="Refresh checkpoints from /api/checkpoints"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${refreshing ? 'animate-spin' : ''}`} aria-hidden="true" />
              </button>
            )}
            {messages.length > 0 && (
              <button
                type="button"
                onClick={handleReset}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium text-slate-700 hover:text-slate-900 border border-slate-200 rounded bg-slate-50 hover:bg-slate-100 whitespace-nowrap shrink-0"
                title="Clear conversation"
              >
                <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Clear</span>
              </button>
            )}
          </div>
        </div>

        <div className={layout === 'stacked' ? 'grid grid-cols-1 sm:grid-cols-2 gap-4' : 'space-y-4'}>
          <label className="block text-xs space-y-1">
            <span className="text-slate-600">Checkpoint</span>
            <select
              value={selectedCheckpoint}
              onChange={(e) => setSelectedCheckpoint(e.target.value)}
              disabled={!hasCheckpoint || loading}
              className="w-full px-2.5 py-2 font-mono border border-slate-300 rounded bg-white text-slate-900 disabled:bg-slate-100"
            >
              {hasCheckpoint ? (
                checkpoints.map((ckpt) => (
                  <option key={ckpt} value={ckpt}>
                    {ckpt}
                  </option>
                ))
              ) : (
                <option value="">No trained checkpoint</option>
              )}
            </select>
          </label>

          <div className="space-y-1.5 text-xs">
            <span className="text-slate-600 block">Weight Precision</span>
            <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded">
              <button
                type="button"
                onClick={() => setUseInt8(true)}
                className={`py-1.5 px-2 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  useInt8
                    ? 'bg-white text-slate-900 shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Int8 Compact
              </button>
              <button
                type="button"
                onClick={() => setUseInt8(false)}
                className={`py-1.5 px-2 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  !useInt8
                    ? 'bg-white text-slate-900 shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                FP32
              </button>
            </div>
          </div>

          <div className="space-y-1.5 text-xs">
            <span className="text-slate-600 block">Prompt Formatting</span>
            <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded">
              <button
                type="button"
                onClick={() => setPromptMode('dialogue')}
                className={`py-1.5 px-2 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  promptMode === 'dialogue'
                    ? 'bg-white text-slate-900 shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Dialogue
              </button>
              <button
                type="button"
                onClick={() => setPromptMode('raw')}
                className={`py-1.5 px-2 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  promptMode === 'raw'
                    ? 'bg-white text-slate-900 shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Raw Prompt
              </button>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3 text-xs">
            <label className="space-y-1">
              <span className="text-slate-600 block">Max Tokens</span>
              <input
                type="number"
                min={4}
                max={128}
                value={maxTokens}
                onChange={(e) => setMaxTokens(Number(e.target.value))}
                className="w-full px-2.5 py-1.5 font-mono tabular-nums border border-slate-300 rounded bg-white text-slate-900"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-600 block">Top-K</span>
              <input
                type="number"
                min={1}
                max={512}
                value={topK}
                disabled={greedy}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="w-full px-2.5 py-1.5 font-mono tabular-nums border border-slate-300 rounded bg-white text-slate-900 disabled:bg-slate-100"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-600 block">Temperature</span>
              <input
                type="number"
                step={0.05}
                min={0.05}
                max={2.0}
                value={temperature}
                disabled={greedy}
                onChange={(e) => setTemperature(Number(e.target.value))}
                className="w-full px-2.5 py-1.5 font-mono tabular-nums border border-slate-300 rounded bg-white text-slate-900 disabled:bg-slate-100"
              />
            </label>
            <label className="flex items-center gap-2 pt-5 text-slate-700 cursor-pointer">
              <input
                type="checkbox"
                checked={greedy}
                onChange={(e) => setGreedy(e.target.checked)}
              />
              <span>Greedy</span>
            </label>
          </div>
        </div>

        <div className="pt-3 border-t border-slate-200 space-y-2">
          <span className="text-xs font-medium text-slate-700 block">Test Prompts</span>
          <div className={layout === 'stacked' ? 'grid grid-cols-1 sm:grid-cols-2 gap-1.5' : 'space-y-1.5'}>
            {SAMPLE_PROMPTS.map((sample) => (
              <button
                key={sample}
                type="button"
                disabled={loading || !hasCheckpoint}
                onClick={() => void sendMessage(sample)}
                className="w-full text-left px-2.5 py-1.5 text-xs font-mono text-slate-700 bg-slate-50 hover:bg-slate-100 border border-slate-200 rounded transition-colors truncate disabled:opacity-50"
                title={sample}
              >
                {sample}
              </button>
            ))}
          </div>
        </div>
      </aside>

      <section className="bg-white border border-slate-200 rounded-md flex flex-col min-h-[520px]">
        <div className="flex flex-wrap items-baseline justify-between gap-4 px-5 py-4 border-b border-slate-200">
          <div>
            <h2 className="text-base font-semibold text-slate-900">KenyaCode Chat</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              100% from-scratch CPU inference · {useInt8 ? 'Int8 quantized' : 'FP32'} · No external APIs
            </p>
          </div>
          <span className="text-xs font-mono tabular-nums text-slate-600">
            {selectedCheckpoint || 'No checkpoint loaded'}
          </span>
        </div>

        {!hasCheckpoint ? (
          <div className="flex-1 flex flex-col items-center justify-center p-8 text-center space-y-2">
            <p className="text-sm font-medium text-slate-800">
              No trained `.kc` checkpoint found in `/api/checkpoints`.
            </p>
            <p className="text-xs text-slate-500 max-w-md">
              Run a training session to create a checkpoint, then click refresh to load it here for local chat inference.
            </p>
          </div>
        ) : (
          <>
            <div
              ref={scrollRef}
              className="flex-1 p-5 space-y-4 overflow-y-auto max-h-[520px]"
            >
              {messages.length === 0 ? (
                <div className="py-16 text-center space-y-2">
                  <p className="text-sm font-medium text-slate-700">
                    Test your RASM model interactively
                  </p>
                  <p className="text-xs text-slate-500 max-w-md mx-auto">
                    Send a coding prompt or English question below, or pick one of the test prompts. Output is generated directly by <span className="font-mono">{selectedCheckpoint}</span> via <span className="font-mono">POST /api/chat</span>.
                  </p>
                </div>
              ) : (
                messages.map((msg) => (
                  <div
                    key={msg.id}
                    className={`flex flex-col ${
                      msg.role === 'user' ? 'items-end' : 'items-start'
                    }`}
                  >
                    <div className="text-[11px] text-slate-500 mb-1">
                      {msg.role === 'user' ? 'You' : 'KenyaCode'}
                    </div>
                    <div
                      className={`max-w-[85%] rounded-md px-3.5 py-2.5 leading-relaxed whitespace-pre-wrap break-words ${
                        msg.role === 'user'
                          ? 'bg-slate-900 text-white text-sm'
                          : promptMode === 'raw'
                            ? 'bg-slate-50 border border-slate-200 text-slate-900 font-mono text-xs'
                            : 'bg-slate-50 border border-slate-200 text-slate-900 text-sm'
                      }`}
                    >
                      {msg.content}
                    </div>
                    {msg.meta && (
                      <div className="mt-1 text-[11px] font-mono tabular-nums text-slate-500">
                        {msg.meta.prompt_token_count.toLocaleString()} prompt
                        {typeof msg.meta.prompt_char_count === 'number' && msg.meta.prompt_char_count > 0
                          ? ` (${msg.meta.prompt_char_count.toLocaleString()} chars)`
                          : ''}{' '}
                        + {msg.meta.generated_token_count} new tok ·{' '}
                        {msg.meta.tokens_per_sec.toFixed(0)} tok/s ·{' '}
                        {msg.meta.ms_per_token.toFixed(3)} ms/tok ·{' '}
                        {msg.meta.precision.toUpperCase()}
                        {typeof msg.meta.peak_rss_mb === 'number' && msg.meta.peak_rss_mb > 0
                          ? ` · RSS ${msg.meta.peak_rss_mb.toFixed(2)} MiB`
                          : ''}
                      </div>
                    )}
                  </div>
                ))
              )}

              {loading && (
                <div className="flex flex-col items-start">
                  <div className="text-[11px] text-slate-500 mb-1">KenyaCode</div>
                  <div className="px-3.5 py-2.5 text-xs font-mono text-slate-500 bg-slate-50 border border-slate-200 rounded-md">
                    Generating tokens on C++20 CPU engine...
                  </div>
                </div>
              )}
            </div>

            {error && (
              <div className="mx-5 mb-3 px-3 py-2 text-xs text-rose-800 bg-rose-50 border border-rose-200 rounded">
                {error}
              </div>
            )}

            <form
              onSubmit={(e) => {
                e.preventDefault();
                void sendMessage();
              }}
              className="p-4 border-t border-slate-200 flex items-end gap-3"
            >
              <textarea
                rows={2}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    void sendMessage();
                  }
                }}
                placeholder="Type a prompt or question to test KenyaCode (Enter to send, Shift+Enter for newline)..."
                disabled={loading}
                className="flex-1 px-3 py-2 text-xs font-mono border border-slate-300 rounded bg-slate-50 text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-600 focus:bg-white resize-none disabled:opacity-60"
              />
              <button
                type="submit"
                disabled={loading || !input.trim()}
                className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-blue-600 hover:bg-blue-700 disabled:opacity-50 rounded transition-colors whitespace-nowrap shrink-0 h-10"
              >
                <Send className="w-3.5 h-3.5" aria-hidden="true" />
                <span>{loading ? 'Sending...' : 'Send'}</span>
              </button>
            </form>
          </>
        )}
      </section>
    </div>
  );
}
