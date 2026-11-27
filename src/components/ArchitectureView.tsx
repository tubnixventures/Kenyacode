import { useState } from 'react';
import type { DatasetStats, InspectResult } from '../types';

interface ArchitectureViewProps {
  initialInspect: InspectResult;
  datasetStats: DatasetStats | null;
}

function formatMiB(bytes: number): string {
  return (bytes / (1024 * 1024)).toFixed(2);
}

export function ArchitectureView({ initialInspect, datasetStats }: ArchitectureViewProps) {
  const [inspect, setInspect] = useState<InspectResult>(initialInspect);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [vocabSize, setVocabSize] = useState(initialInspect.model.vocab_size);
  const [embedDim, setEmbedDim] = useState(initialInspect.model.embed_dim);
  const [hiddenDim, setHiddenDim] = useState(initialInspect.model.hidden_dim);
  const [memorySlots, setMemorySlots] = useState(initialInspect.model.memory_slots);
  const [keyDim, setKeyDim] = useState(initialInspect.model.key_dim);
  const [valueDim, setValueDim] = useState(initialInspect.model.value_dim);
  const [topK, setTopK] = useState(initialInspect.model.top_k);
  const [memoryMode, setMemoryMode] = useState(initialInspect.model.memory_mode);
  const [batchSize, setBatchSize] = useState(4);
  const [seqLen, setSeqLen] = useState(64);

  async function runProbe(override?: Partial<{
    configName: string;
    vocab_size: number;
    embed_dim: number;
    hidden_dim: number;
    memory_slots: number;
    key_dim: number;
    value_dim: number;
    top_k: number;
    memory_mode: string;
    batch_size: number;
    seq_len: number;
  }>) {
    setLoading(true);
    setError(null);
    try {
      const payload = override?.configName
        ? { configName: override.configName }
        : {
            vocab_size: override?.vocab_size ?? vocabSize,
            embed_dim: override?.embed_dim ?? embedDim,
            hidden_dim: override?.hidden_dim ?? hiddenDim,
            memory_slots: override?.memory_slots ?? memorySlots,
            key_dim: override?.key_dim ?? keyDim,
            value_dim: override?.value_dim ?? valueDim,
            top_k: override?.top_k ?? topK,
            memory_mode: override?.memory_mode ?? memoryMode,
            batch_size: override?.batch_size ?? batchSize,
            seq_len: override?.seq_len ?? seqLen,
          };
      const resp = await fetch('/api/inspect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!resp.ok) {
        const msg = await resp.json();
        throw new Error(msg.error || 'Failed to inspect configuration');
      }
      const data: InspectResult = await resp.json();
      setInspect(data);
      setVocabSize(data.model.vocab_size);
      setEmbedDim(data.model.embed_dim);
      setHiddenDim(data.model.hidden_dim);
      setMemorySlots(data.model.memory_slots);
      setKeyDim(data.model.key_dim);
      setValueDim(data.model.value_dim);
      setTopK(data.model.top_k);
      setMemoryMode(data.model.memory_mode);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  }

  const bd = inspect.breakdown;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[340px_1fr] gap-6 items-start">
      <section className="bg-white border border-slate-200 rounded-md p-5 space-y-5">
        <div className="space-y-1">
          <h2 className="text-base font-semibold text-slate-900">RASM Dimension Probe</h2>
          <p className="text-xs text-slate-500">
            Computes exact parameter counts and FP32 RAM footprints via the C++20 model engine.
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            onClick={() => runProbe({ configName: 'base.json' })}
            className="px-3 py-1.5 text-xs font-medium bg-slate-100 hover:bg-slate-200 text-slate-800 rounded transition-colors whitespace-nowrap shrink-0"
          >
            Base (8192)
          </button>
          <button
            type="button"
            onClick={() => runProbe({ configName: 'small.json' })}
            className="px-3 py-1.5 text-xs font-medium bg-slate-100 hover:bg-slate-200 text-slate-800 rounded transition-colors whitespace-nowrap shrink-0"
          >
            Small Dev
          </button>
          <button
            type="button"
            onClick={() => runProbe({ configName: 'ablation_a_recurrent.json' })}
            className="px-3 py-1.5 text-xs font-medium bg-slate-100 hover:bg-slate-200 text-slate-800 rounded transition-colors whitespace-nowrap shrink-0"
          >
            Recurrent Only
          </button>
        </div>

        <div className="grid grid-cols-2 gap-3 text-xs">
          <label className="space-y-1">
            <span className="text-slate-600 block">Vocabulary Size</span>
            <input
              type="number"
              min={262}
              max={65536}
              value={vocabSize}
              onChange={(e) => setVocabSize(Number(e.target.value))}
              className="w-full px-2.5 py-1.5 font-mono border border-slate-300 rounded text-slate-900 bg-white"
            />
          </label>
          <label className="space-y-1">
            <span className="text-slate-600 block">Embed Dim</span>
            <input
              type="number"
              min={8}
              max={1024}
              value={embedDim}
              onChange={(e) => setEmbedDim(Number(e.target.value))}
              className="w-full px-2.5 py-1.5 font-mono border border-slate-300 rounded text-slate-900 bg-white"
            />
          </label>
          <label className="space-y-1">
            <span className="text-slate-600 block">Hidden Dim</span>
            <input
              type="number"
              min={8}
              max={1024}
              value={hiddenDim}
              onChange={(e) => setHiddenDim(Number(e.target.value))}
              className="w-full px-2.5 py-1.5 font-mono border border-slate-300 rounded text-slate-900 bg-white"
            />
          </label>
          <label className="space-y-1">
            <span className="text-slate-600 block">Memory Mode</span>
            <select
              value={memoryMode}
              onChange={(e) => setMemoryMode(e.target.value)}
              className="w-full px-2.5 py-1.5 font-mono border border-slate-300 rounded text-slate-900 bg-white"
            >
              <option value="sparse_topk">sparse_topk</option>
              <option value="dense">dense</option>
              <option value="none">none</option>
            </select>
          </label>
          <label className="space-y-1">
            <span className="text-slate-600 block">Memory Slots</span>
            <input
              type="number"
              min={0}
              max={2048}
              value={memorySlots}
              onChange={(e) => setMemorySlots(Number(e.target.value))}
              disabled={memoryMode === 'none'}
              className="w-full px-2.5 py-1.5 font-mono border border-slate-300 rounded text-slate-900 bg-white disabled:bg-slate-100"
            />
          </label>
          <label className="space-y-1">
            <span className="text-slate-600 block">Top-K Slots</span>
            <input
              type="number"
              min={0}
              max={2048}
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              disabled={memoryMode === 'none'}
              className="w-full px-2.5 py-1.5 font-mono border border-slate-300 rounded text-slate-900 bg-white disabled:bg-slate-100"
            />
          </label>
          <label className="space-y-1">
            <span className="text-slate-600 block">Key / Value Dim</span>
            <input
              type="number"
              min={4}
              max={256}
              value={keyDim}
              onChange={(e) => {
                const v = Number(e.target.value);
                setKeyDim(v);
                setValueDim(v);
              }}
              disabled={memoryMode === 'none'}
              className="w-full px-2.5 py-1.5 font-mono border border-slate-300 rounded text-slate-900 bg-white disabled:bg-slate-100"
            />
          </label>
          <label className="space-y-1">
            <span className="text-slate-600 block">Batch x SeqLen</span>
            <div className="flex gap-1.5">
              <input
                type="number"
                min={1}
                max={64}
                value={batchSize}
                onChange={(e) => setBatchSize(Number(e.target.value))}
                className="w-1/2 px-2 py-1.5 font-mono border border-slate-300 rounded text-slate-900 bg-white"
              />
              <input
                type="number"
                min={8}
                max={512}
                value={seqLen}
                onChange={(e) => setSeqLen(Number(e.target.value))}
                className="w-1/2 px-2 py-1.5 font-mono border border-slate-300 rounded text-slate-900 bg-white"
              />
            </div>
          </label>
        </div>

        <button
          type="button"
          disabled={loading}
          onClick={() => runProbe()}
          className="w-full py-2 px-4 text-sm font-medium text-white bg-blue-600 hover:bg-blue-700 disabled:opacity-50 rounded transition-colors"
        >
          {loading ? 'Calculating...' : 'Recalculate Parameters'}
        </button>

        {error && <p className="text-xs text-rose-700">{error}</p>}
      </section>

      <div className="space-y-6">
        <section className="bg-white border border-slate-200 rounded-md p-5">
          <div className="flex flex-wrap items-baseline justify-between gap-4 pb-4 border-b border-slate-200">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Exact Parameter & Memory Breakdown
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                {inspect.name} · Mode: {inspect.model.memory_mode} · SSE4.1:{' '}
                {inspect.sse41_supported ? 'Supported' : 'Scalar only'}
              </p>
            </div>
            <div className="text-right">
              <div className="text-2xl font-semibold font-mono text-slate-900">
                {bd.total_params.toLocaleString()}
              </div>
              <div className="text-xs text-slate-500">Total Trainable Parameters</div>
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-5 gap-4 py-4 border-b border-slate-200">
            <div>
              <div className="text-xs text-slate-500">Weights (FP32)</div>
              <div className="text-lg font-semibold font-mono text-slate-900">
                {formatMiB(bd.weight_bytes)} <span className="text-xs font-normal text-slate-500">MiB</span>
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Gradients (FP32)</div>
              <div className="text-lg font-semibold font-mono text-slate-900">
                {formatMiB(bd.gradient_bytes)} <span className="text-xs font-normal text-slate-500">MiB</span>
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">AdamW (m + v)</div>
              <div className="text-lg font-semibold font-mono text-slate-900">
                {formatMiB(bd.optimizer_state_bytes)} <span className="text-xs font-normal text-slate-500">MiB</span>
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Batch Activations</div>
              <div className="text-lg font-semibold font-mono text-slate-900">
                {formatMiB(bd.batch_activation_bytes)} <span className="text-xs font-normal text-slate-500">MiB</span>
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Total Est. RAM</div>
              <div className="text-lg font-semibold font-mono text-blue-700">
                {formatMiB(bd.total_estimated_ram_bytes)} <span className="text-xs font-normal text-slate-500">MiB</span>
              </div>
            </div>
          </div>

          <div className="overflow-x-auto pt-3">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-slate-200 text-xs text-slate-500 text-left">
                  <th className="py-2 pr-4 font-medium">Component</th>
                  <th className="py-2 px-4 font-medium">Matrix Shape</th>
                  <th className="py-2 px-4 font-medium text-right">Parameters</th>
                  <th className="py-2 pl-4 font-medium text-right">FP32 Bytes</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {bd.components.map((c) => (
                  <tr key={c.component} className="hover:bg-slate-50">
                    <td className="py-2 pr-4 text-slate-800">{c.component}</td>
                    <td className="py-2 px-4 font-mono text-xs text-slate-600">{c.shape}</td>
                    <td className="py-2 px-4 font-mono text-right text-slate-900">
                      {c.params.toLocaleString()}
                    </td>
                    <td className="py-2 pl-4 font-mono text-right text-slate-600">
                      {c.bytes.toLocaleString()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {datasetStats && (
          <section className="bg-white border border-slate-200 rounded-md p-5">
            <div className="flex flex-wrap items-baseline justify-between gap-4 pb-3 border-b border-slate-200">
              <h3 className="text-sm font-semibold text-slate-900">
                Prepared Research Corpus Summary
              </h3>
              <span className="text-xs text-slate-500">
                {datasetStats.files_kept} files kept · {datasetStats.files_duplicate_skipped} duplicates skipped · {datasetStats.secrets_redacted} secrets redacted
              </span>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 pt-4">
              <div>
                <div className="text-xs text-slate-500">Domain Ratio</div>
                <div className="text-sm font-mono font-semibold text-slate-900 mt-1">
                  {datasetStats.swe_percent.toFixed(1)}% SWE / {datasetStats.english_percent.toFixed(1)}% EN
                </div>
              </div>
              <div>
                <div className="text-xs text-slate-500">Train Split</div>
                <div className="text-sm font-mono font-semibold text-slate-900 mt-1">
                  {datasetStats.train_tokens.toLocaleString()} tokens
                </div>
              </div>
              <div>
                <div className="text-xs text-slate-500">Validation Split</div>
                <div className="text-sm font-mono font-semibold text-slate-900 mt-1">
                  {datasetStats.val_tokens.toLocaleString()} tokens
                </div>
              </div>
              <div>
                <div className="text-xs text-slate-500">Test Split</div>
                <div className="text-sm font-mono font-semibold text-slate-900 mt-1">
                  {datasetStats.test_tokens.toLocaleString()} tokens
                </div>
              </div>
            </div>
          </section>
        )}
      </div>
    </div>
  );
}
