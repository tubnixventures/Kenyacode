import { useState } from 'react';
import type { BenchResult, GradCheckResult } from '../types';

export function VerificationView() {
  const [mode, setMode] = useState<'sparse_topk' | 'dense' | 'none'>('sparse_topk');
  const [gradResult, setGradResult] = useState<GradCheckResult | null>(null);
  const [gradLoading, setGradLoading] = useState(false);

  const [iters, setIters] = useState(25);
  const [threads, setThreads] = useState(2);
  const [benchResult, setBenchResult] = useState<BenchResult | null>(null);
  const [benchLoading, setBenchLoading] = useState(false);

  const [error, setError] = useState<string | null>(null);

  async function runGradCheck() {
    setGradLoading(true);
    setError(null);
    try {
      const resp = await fetch('/api/gradcheck', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || 'Gradient check failed');
      setGradResult(data);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setGradLoading(false);
    }
  }

  async function runBench() {
    setBenchLoading(true);
    setError(null);
    try {
      const resp = await fetch('/api/bench', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ iters, threads }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || 'Benchmark failed');
      setBenchResult(data);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBenchLoading(false);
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
          <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-slate-200">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Finite-Difference Gradient Verification
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Central difference check across all BPTT tensors (holding discrete top-k indices fixed).
              </p>
            </div>
            <div className="flex items-center gap-2">
              <select
                value={mode}
                onChange={(e) => setMode(e.target.value as 'sparse_topk' | 'dense' | 'none')}
                className="px-2.5 py-1.5 text-xs font-mono border border-slate-300 rounded bg-white text-slate-900"
              >
                <option value="sparse_topk">sparse_topk</option>
                <option value="dense">dense</option>
                <option value="none">none</option>
              </select>
              <button
                type="button"
                disabled={gradLoading}
                onClick={runGradCheck}
                className="px-4 py-1.5 text-xs font-medium text-white bg-blue-600 hover:bg-blue-700 disabled:opacity-50 rounded whitespace-nowrap shrink-0"
              >
                {gradLoading ? 'Running...' : 'Run GradCheck'}
              </button>
            </div>
          </div>

          {!gradResult ? (
            <div className="py-8 text-center text-sm text-slate-500">
              Select a memory mode and run finite-difference gradient verification to inspect per-tensor error bounds.
            </div>
          ) : (
            <div className="space-y-3">
              <div className="flex items-center justify-between text-xs bg-slate-50 border border-slate-200 rounded px-3 py-2">
                <span>
                  Mode: <strong className="font-mono">{gradResult.mode}</strong> · AdamW Step:{' '}
                  <strong className={gradResult.optimizer_check_passed ? 'text-emerald-700' : 'text-rose-700'}>
                    {gradResult.optimizer_check_passed ? 'PASS' : 'FAIL'}
                  </strong>
                </span>
                <span className={`font-semibold ${gradResult.all_passed ? 'text-emerald-700' : 'text-rose-700'}`}>
                  {gradResult.all_passed ? 'ALL CHECKS PASSED' : 'CHECK FAILED'}
                </span>
              </div>

              <div className="overflow-x-auto max-h-[420px] overflow-y-auto">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500 text-left">
                      <th className="py-2 pr-3 font-medium">Tensor</th>
                      <th className="py-2 px-3 font-medium text-right">Checked</th>
                      <th className="py-2 px-3 font-medium text-right">Max Abs Err</th>
                      <th className="py-2 px-3 font-medium text-right">Max Rel Err</th>
                      <th className="py-2 pl-3 font-medium text-right">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {gradResult.entries.map((e) => (
                      <tr key={e.tensor} className="hover:bg-slate-50">
                        <td className="py-1.5 pr-3 font-mono font-medium text-slate-900">{e.tensor}</td>
                        <td className="py-1.5 px-3 font-mono text-right text-slate-600">{e.checked}</td>
                        <td className="py-1.5 px-3 font-mono text-right text-slate-700">
                          {e.max_abs_err.toExponential(2)}
                        </td>
                        <td className="py-1.5 px-3 font-mono text-right text-slate-700">
                          {e.max_rel_err.toExponential(2)}
                        </td>
                        <td
                          className={`py-1.5 pl-3 font-mono text-right font-semibold ${
                            e.passed ? 'text-emerald-700' : 'text-rose-700'
                          }`}
                        >
                          {e.passed ? 'PASS' : 'FAIL'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </section>

        <section className="bg-white border border-slate-200 rounded-md p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-slate-200">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                CPU Scalar vs. SSE4.1 Benchmarks
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Measures Intel Core i3-2120 compatible kernels (no AVX2) and numerical equivalence.
              </p>
            </div>
            <div className="flex items-center gap-2">
              <label className="text-xs text-slate-600 flex items-center gap-1.5">
                <span>Threads</span>
                <select
                  value={threads}
                  onChange={(e) => setThreads(Number(e.target.value))}
                  className="px-2 py-1 font-mono border border-slate-300 rounded bg-white text-slate-900"
                >
                  <option value={1}>1</option>
                  <option value={2}>2</option>
                  <option value={4}>4</option>
                </select>
              </label>
              <label className="text-xs text-slate-600 flex items-center gap-1.5">
                <span>Iters</span>
                <input
                  type="number"
                  min={5}
                  max={100}
                  value={iters}
                  onChange={(e) => setIters(Number(e.target.value))}
                  className="w-16 px-2 py-1 font-mono border border-slate-300 rounded bg-white text-slate-900"
                />
              </label>
              <button
                type="button"
                disabled={benchLoading}
                onClick={runBench}
                className="px-4 py-1.5 text-xs font-medium text-white bg-blue-600 hover:bg-blue-700 disabled:opacity-50 rounded whitespace-nowrap shrink-0"
              >
                {benchLoading ? 'Benchmarking...' : 'Run Benchmark'}
              </button>
            </div>
          </div>

          {!benchResult ? (
            <div className="py-8 text-center text-sm text-slate-500">
              Run CPU benchmarks to measure scalar vs. SSE4.1 dot product, matvec, and full RASM forward throughput.
            </div>
          ) : (
            <div className="space-y-4">
              <div className="grid grid-cols-2 gap-4">
                <div className="border border-slate-200 rounded p-3 bg-slate-50">
                  <div className="text-xs text-slate-500">Scalar Forward Throughput</div>
                  <div className="text-xl font-semibold font-mono text-slate-900 mt-1">
                    {benchResult.scalar_forward_tok_s.toFixed(1)}{' '}
                    <span className="text-xs font-normal text-slate-500">tok/s</span>
                  </div>
                </div>
                <div className="border border-slate-200 rounded p-3 bg-slate-50">
                  <div className="text-xs text-slate-500">SSE4.1 Forward Throughput</div>
                  <div className="text-xl font-semibold font-mono text-blue-700 mt-1">
                    {benchResult.sse41_forward_tok_s.toFixed(1)}{' '}
                    <span className="text-xs font-normal text-slate-500">tok/s</span>
                  </div>
                </div>
              </div>

              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500 text-left">
                    <th className="py-2 pr-3 font-medium">Kernel</th>
                    <th className="py-2 px-3 font-medium text-right">Scalar</th>
                    <th className="py-2 px-3 font-medium text-right">SSE4.1</th>
                    <th className="py-2 pl-3 font-medium text-right">Speedup</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  <tr>
                    <td className="py-2 pr-3 text-slate-800">Dot Product (192-d)</td>
                    <td className="py-2 px-3 font-mono text-right">{benchResult.scalar_dot_ms.toFixed(3)} ms</td>
                    <td className="py-2 px-3 font-mono text-right">{benchResult.sse41_dot_ms.toFixed(3)} ms</td>
                    <td className="py-2 pl-3 font-mono text-right text-blue-700 font-semibold">
                      {(benchResult.scalar_dot_ms / Math.max(1e-6, benchResult.sse41_dot_ms)).toFixed(2)}x
                    </td>
                  </tr>
                  <tr>
                    <td className="py-2 pr-3 text-slate-800">MatVec Add (512x192)</td>
                    <td className="py-2 px-3 font-mono text-right">{benchResult.scalar_matvec_ms.toFixed(3)} ms</td>
                    <td className="py-2 px-3 font-mono text-right">{benchResult.sse41_matvec_ms.toFixed(3)} ms</td>
                    <td className="py-2 pl-3 font-mono text-right text-blue-700 font-semibold">
                      {(benchResult.scalar_matvec_ms / Math.max(1e-6, benchResult.sse41_matvec_ms)).toFixed(2)}x
                    </td>
                  </tr>
                </tbody>
              </table>

              <div className="text-xs text-slate-600 flex justify-between pt-2 border-t border-slate-200">
                <span>SSE4.1 Hardware Flag: {benchResult.sse41_supported ? 'Detected' : 'Absent'}</span>
                <span className="font-mono">
                  Max Scalar/SSE4.1 Diff: {benchResult.max_numerical_diff.toExponential(2)}
                </span>
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
