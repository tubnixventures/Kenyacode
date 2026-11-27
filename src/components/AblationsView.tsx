import { useState } from 'react';
import type { AblationResponse } from '../types';

export function AblationsView() {
  const [steps, setSteps] = useState(25);
  const [threads, setThreads] = useState(2);
  const [loading, setLoading] = useState(false);
  const [data, setData] = useState<AblationResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function runAblations() {
    setLoading(true);
    setError(null);
    try {
      const resp = await fetch('/api/ablate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ steps, threads }),
      });
      const json = await resp.json();
      if (!resp.ok) throw new Error(json.error || 'Ablation suite failed');
      setData(json);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  }

  const maxInfTps = data
    ? Math.max(...data.experiments.map((e) => e.inference_tok_per_sec), 1)
    : 1;

  return (
    <div className="space-y-6">
      <section className="bg-white border border-slate-200 rounded-md p-5">
        <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-200">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Controlled Architecture Ablation Suite
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Compares Recurrent-Only (Exp A), Dense Memory (Exp B), Sparse Top-4 (Exp C), and Sparse Top-8 (Exp D) with identical tokenizer, splits, and seed.
            </p>
          </div>
          <div className="flex items-center gap-3">
            <label className="text-xs text-slate-600 flex items-center gap-1.5">
              <span>Steps</span>
              <input
                type="number"
                min={5}
                max={80}
                value={steps}
                onChange={(e) => setSteps(Number(e.target.value))}
                className="w-16 px-2 py-1.5 font-mono border border-slate-300 rounded bg-white text-slate-900"
              />
            </label>
            <label className="text-xs text-slate-600 flex items-center gap-1.5">
              <span>Threads</span>
              <select
                value={threads}
                onChange={(e) => setThreads(Number(e.target.value))}
                className="px-2 py-1.5 font-mono border border-slate-300 rounded bg-white text-slate-900"
              >
                <option value={1}>1</option>
                <option value={2}>2</option>
                <option value={4}>4</option>
              </select>
            </label>
            <button
              type="button"
              disabled={loading}
              onClick={runAblations}
              className="px-4 py-2 text-xs font-medium text-white bg-blue-600 hover:bg-blue-700 disabled:opacity-50 rounded whitespace-nowrap shrink-0"
            >
              {loading ? 'Running 4 Experiments...' : 'Run Ablation Suite'}
            </button>
          </div>
        </div>

        {error && <p className="text-sm text-rose-700 pt-3">{error}</p>}

        {!data ? (
          <div className="py-12 text-center text-sm text-slate-500">
            Execute the controlled ablation suite to measure validation loss, parameter efficiency, and inference speed across memory modes.
          </div>
        ) : (
          <div className="space-y-6 pt-4">
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-slate-200 text-xs text-slate-500 text-left">
                    <th className="py-2 pr-4 font-medium">Experiment</th>
                    <th className="py-2 px-3 font-medium">Mode / k</th>
                    <th className="py-2 px-3 font-medium text-right">Params</th>
                    <th className="py-2 px-3 font-medium text-right">Train Loss</th>
                    <th className="py-2 px-3 font-medium text-right">Val Loss</th>
                    <th className="py-2 px-3 font-medium text-right">Val PPL</th>
                    <th className="py-2 px-3 font-medium text-right">Top-1 Acc</th>
                    <th className="py-2 px-3 font-medium text-right">Acc / 100k</th>
                    <th className="py-2 px-3 font-medium text-right">Train Time</th>
                    <th className="py-2 pl-3 font-medium text-right">Inf tok/s</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {data.experiments.map((exp) => (
                    <tr key={exp.name} className="hover:bg-slate-50">
                      <td className="py-2.5 pr-4 font-medium text-slate-900">{exp.name}</td>
                      <td className="py-2.5 px-3 font-mono text-xs text-slate-600">
                        {exp.memory_mode} ({exp.top_k})
                      </td>
                      <td className="py-2.5 px-3 font-mono text-right text-slate-800">
                        {exp.total_params.toLocaleString()}
                      </td>
                      <td className="py-2.5 px-3 font-mono text-right text-slate-800">
                        {exp.final_train_loss.toFixed(4)}
                      </td>
                      <td className="py-2.5 px-3 font-mono text-right font-semibold text-blue-700">
                        {exp.val_loss.toFixed(4)}
                      </td>
                      <td className="py-2.5 px-3 font-mono text-right text-slate-700">
                        {exp.val_perplexity.toFixed(2)}
                      </td>
                      <td className="py-2.5 px-3 font-mono text-right text-slate-800">
                        {(exp.val_top1_acc * 100).toFixed(2)}%
                      </td>
                      <td className="py-2.5 px-3 font-mono text-right text-slate-700">
                        {(exp.acc_per_100k_params * 100).toFixed(2)}%
                      </td>
                      <td className="py-2.5 px-3 font-mono text-right text-slate-700">
                        {exp.train_time_sec.toFixed(2)}s
                      </td>
                      <td className="py-2.5 pl-3 font-mono text-right text-slate-900">
                        {exp.inference_tok_per_sec.toFixed(0)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="pt-2 border-t border-slate-200 space-y-3">
              <h3 className="text-xs font-semibold text-slate-700">
                Inference Throughput Comparison (tokens / sec)
              </h3>
              <div className="space-y-2.5">
                {data.experiments.map((exp) => {
                  const pct = Math.max(4, (exp.inference_tok_per_sec / maxInfTps) * 100);
                  return (
                    <div key={exp.name} className="grid grid-cols-[190px_1fr_90px] items-center gap-3 text-xs">
                      <span className="text-slate-700 truncate">{exp.name}</span>
                      <div className="h-2.5 bg-slate-100 rounded-sm overflow-hidden">
                        <div
                          className="h-full bg-blue-600 transition-all"
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                      <span className="font-mono text-right text-slate-900">
                        {exp.inference_tok_per_sec.toFixed(0)} tok/s
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
