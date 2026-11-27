import { useEffect, useState } from 'react';
import type { GenerateResponse, TokenizeResponse } from '../types';

export function InferenceTokenizerView({ checkpoints }: { checkpoints: string[] }) {
  const [tokInput, setTokInput] = useState(
    'function binarySearch(arr, target) {\n    return arr.indexOf(target);\n}'
  );
  const [tokResult, setTokResult] = useState<TokenizeResponse | null>(null);
  const [tokLoading, setTokLoading] = useState(false);

  const [selectedCheckpoint, setSelectedCheckpoint] = useState(
    checkpoints[0] ?? 'models/experimental_swe_en/latest.kc'
  );
  const [prompt, setPrompt] = useState('function binarySearch(sortedValues');
  const [maxTokens, setMaxTokens] = useState(32);
  const [temperature, setTemperature] = useState(0.6);
  const [topK, setTopK] = useState(16);
  const [greedy, setGreedy] = useState(false);
  const [useInt8, setUseInt8] = useState(true);
  const [genResult, setGenResult] = useState<GenerateResponse | null>(null);
  const [genLoading, setGenLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (checkpoints.length > 0 && !checkpoints.includes(selectedCheckpoint)) {
      setSelectedCheckpoint(checkpoints[0]);
    }
  }, [checkpoints, selectedCheckpoint]);

  async function runTokenize() {
    setTokLoading(true);
    setError(null);
    try {
      const resp = await fetch('/api/tokenizer/encode', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: tokInput }),
      });
      const json = await resp.json();
      if (!resp.ok) throw new Error(json.error || 'Tokenization failed');
      setTokResult(json);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setTokLoading(false);
    }
  }

  async function runGenerate() {
    setGenLoading(true);
    setError(null);
    try {
      const resp = await fetch('/api/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt,
          checkpoint: selectedCheckpoint,
          maxTokens,
          temperature,
          topK,
          greedy,
          useInt8,
        }),
      });
      const json = await resp.json();
      if (!resp.ok) throw new Error(json.error || 'Generation failed');
      setGenResult(json);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setGenLoading(false);
    }
  }

  async function handleContextFileStream(file: File | undefined) {
    if (!file || genLoading) return;
    setGenLoading(true);
    setError(null);
    try {
      const params = new URLSearchParams({
        checkpoint: selectedCheckpoint,
        maxTokens: String(maxTokens),
        temperature: String(temperature),
        topK: String(topK),
        greedy: String(greedy),
        useInt8: String(useInt8),
      });
      const resp = await fetch(`/api/context/generate?${params.toString()}`, {
        method: 'POST',
        headers: { 'Content-Type': 'text/plain' },
        body: file,
      });
      const json = await resp.json();
      if (!resp.ok) throw new Error(json.error || 'Context stream generation failed');
      setGenResult(json);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setGenLoading(false);
    }
  }

  return (
    <div className="space-y-6">
      {error && (
        <div className="bg-rose-50 border border-rose-200 text-rose-800 px-4 py-3 rounded text-sm">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-start">
        <section className="bg-white border border-slate-200 rounded-md p-5 space-y-4">
          <div className="flex items-center justify-between gap-3 pb-3 border-b border-slate-200">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Byte-Level BPE Tokenizer
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Lossless byte-level segmentation preserving code indentation, operators, and UTF-8.
              </p>
            </div>
            <button
              type="button"
              disabled={tokLoading}
              onClick={runTokenize}
              className="px-4 py-1.5 text-xs font-medium text-white bg-blue-600 hover:bg-blue-700 disabled:opacity-50 rounded whitespace-nowrap shrink-0"
            >
              {tokLoading ? 'Encoding...' : 'Encode Text'}
            </button>
          </div>

          <textarea
            rows={4}
            value={tokInput}
            onChange={(e) => setTokInput(e.target.value)}
            className="w-full p-3 font-mono text-xs border border-slate-300 rounded bg-slate-50 text-slate-900"
          />

          {tokResult && (
            <div className="space-y-3">
              <div className="flex justify-between text-xs text-slate-600">
                <span>Token Count: <strong className="font-mono text-slate-900">{tokResult.token_count}</strong></span>
                <span>Bytes: <strong className="font-mono text-slate-900">{new TextEncoder().encode(tokInput).length}</strong></span>
              </div>
              <div className="p-3 bg-slate-50 border border-slate-200 rounded font-mono text-xs text-slate-800 leading-relaxed max-h-48 overflow-y-auto break-words">
                {tokResult.ids.map((id, idx) => (
                  <span key={`${id}-${idx}`} className="inline-block mr-2 mb-1">
                    <span className="text-slate-400">{id}:</span>
                    <span className="text-slate-900">
                      {JSON.stringify(tokResult.pieces[idx])}
                    </span>
                  </span>
                ))}
              </div>
            </div>
          )}
        </section>

        <section className="bg-white border border-slate-200 rounded-md p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-slate-200">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Standalone RASM Inference
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                O(1)-RAM streaming inference supporting &gt;3M to &gt;50M character contexts on CPU.
              </p>
            </div>
            <button
              type="button"
              disabled={genLoading || checkpoints.length === 0}
              onClick={runGenerate}
              className="px-4 py-1.5 text-xs font-medium text-white bg-blue-600 hover:bg-blue-700 disabled:opacity-50 rounded whitespace-nowrap shrink-0"
            >
              {genLoading ? 'Generating...' : 'Generate'}
            </button>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-[1fr_auto] gap-3 items-end text-xs">
            <label className="space-y-1">
              <span className="text-slate-600 block">Checkpoint</span>
              <select
                value={selectedCheckpoint}
                onChange={(e) => setSelectedCheckpoint(e.target.value)}
                disabled={checkpoints.length === 0 || genLoading}
                className="w-full px-2.5 py-1.5 font-mono border border-slate-300 rounded bg-white text-slate-900 disabled:bg-slate-100"
              >
                {checkpoints.length > 0 ? (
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

            <label className="inline-flex items-center gap-2 py-1.5 px-3 border border-slate-300 rounded bg-slate-50 hover:bg-slate-100 text-slate-700 cursor-pointer whitespace-nowrap">
              <input
                type="file"
                accept=".txt,.md,.ts,.tsx,.js,.cpp,.hpp,.sql,.json"
                disabled={genLoading || checkpoints.length === 0}
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  void handleContextFileStream(f);
                  e.target.value = '';
                }}
                className="hidden"
              />
              <span>Stream Context File (&le;64 MB)</span>
            </label>
          </div>

          <textarea
            rows={3}
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            className="w-full p-3 font-mono text-xs border border-slate-300 rounded bg-slate-50 text-slate-900"
          />

          <div className="grid grid-cols-5 gap-3 text-xs items-end">
            <label className="space-y-1">
              <span className="text-slate-600 block">Max Tokens</span>
              <input
                type="number"
                min={1}
                max={256}
                value={maxTokens}
                onChange={(e) => setMaxTokens(Number(e.target.value))}
                className="w-full px-2 py-1.5 font-mono border border-slate-300 rounded bg-white text-slate-900"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-600 block">Temp</span>
              <input
                type="number"
                step={0.1}
                min={0.1}
                max={2.0}
                value={temperature}
                onChange={(e) => setTemperature(Number(e.target.value))}
                disabled={greedy}
                className="w-full px-2 py-1.5 font-mono border border-slate-300 rounded bg-white text-slate-900 disabled:bg-slate-100"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-600 block">Top-K</span>
              <input
                type="number"
                min={1}
                max={512}
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                disabled={greedy}
                className="w-full px-2 py-1.5 font-mono border border-slate-300 rounded bg-white text-slate-900 disabled:bg-slate-100"
              />
            </label>
            <label className="flex items-center gap-2 py-1.5 text-slate-700 cursor-pointer">
              <input
                type="checkbox"
                checked={useInt8}
                onChange={(e) => setUseInt8(e.target.checked)}
              />
              <span>Int8</span>
            </label>
            <label className="flex items-center gap-2 py-1.5 text-slate-700 cursor-pointer">
              <input
                type="checkbox"
                checked={greedy}
                onChange={(e) => setGreedy(e.target.checked)}
              />
              <span>Greedy</span>
            </label>
          </div>

          {genResult && (
            <div className="space-y-2">
              <pre className="p-3 bg-slate-50 border border-slate-200 rounded font-mono text-xs text-slate-900 whitespace-pre-wrap break-words">
                <span className="text-slate-500">{genResult.prompt}</span>
                <span className="text-blue-700 font-semibold">{genResult.generated_text}</span>
              </pre>
              <div className="flex flex-wrap justify-between gap-2 text-xs font-mono text-slate-500">
                <span>
                  {typeof genResult.prompt_char_count === 'number'
                    ? `${genResult.prompt_char_count.toLocaleString()} chars · `
                    : ''}
                  {genResult.prompt_token_count.toLocaleString()} prompt + {genResult.generated_token_count} new tokens
                </span>
                <span>
                  {genResult.tokens_per_sec.toFixed(1)} tok/s · {genResult.ms_per_token.toFixed(3)} ms/tok
                  {typeof genResult.peak_rss_mb === 'number' && genResult.peak_rss_mb > 0
                    ? ` · ${genResult.peak_rss_mb.toFixed(2)} MiB RSS`
                    : ''}
                </span>
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
