import { useEffect, useRef, useState } from 'react';
import type {
  DatasetStats,
  EvaluationMetrics,
  RssLogEntry,
  TrainEvalResponse,
  TrainHistoryPoint,
  TrainSummary,
} from '../types';
import {
  parseCppRssLogLine,
  RssMemoryMonitor,
  type RawBackendLog,
} from './RssMemoryMonitor';

interface CustomDatasetFile {
  domain: 'code' | 'english';
  filename: string;
  bytes: number;
}

const DIALOGUE_SAMPLE = `Question: How do you check if a number is even in TypeScript?
Answer: You can use the modulo operator: const isEven = (n: number): boolean => n % 2 === 0;

Question: What makes RASM memory efficient on CPU?
Answer: RASM uses a single compact recurrent layer, sparse top-k associative memory lookups, BF16 AdamW states, and Int8 weights for inference.`;

function LossCurveSvg({ history }: { history: TrainHistoryPoint[] }) {
  if (history.length < 2) return null;
  const width = 680;
  const height = 220;
  const padL = 48;
  const padR = 16;
  const padT = 16;
  const padB = 28;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const trainLosses = history.map((h) => h.train_loss);
  const valPoints = history.filter((h) => h.val_loss >= 0);
  const allVals = [...trainLosses, ...valPoints.map((v) => v.val_loss)];
  const minLoss = Math.min(...allVals) * 0.98;
  const maxLoss = Math.max(...allVals) * 1.02;
  const range = Math.max(0.05, maxLoss - minLoss);
  const maxStep = history[history.length - 1].step;
  const minStep = history[0].step;
  const stepSpan = Math.max(1, maxStep - minStep);

  const toX = (step: number) => padL + ((step - minStep) / stepSpan) * plotW;
  const toY = (loss: number) => padT + (1 - (loss - minLoss) / range) * plotH;

  const trainPath = history
    .map((h, i) => `${i === 0 ? 'M' : 'L'} ${toX(h.step).toFixed(1)} ${toY(h.train_loss).toFixed(1)}`)
    .join(' ');

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-auto border border-slate-200 rounded bg-slate-50">
      {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
        const y = padT + frac * plotH;
        const val = maxLoss - frac * range;
        return (
          <g key={frac}>
            <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#E2E8F0" strokeWidth="1" />
            <text x={padL - 6} y={y + 4} textAnchor="end" className="fill-slate-500 text-[10px] font-mono">
              {val.toFixed(2)}
            </text>
          </g>
        );
      })}
      <path d={trainPath} fill="none" stroke="#2563EB" strokeWidth="2" />
      {valPoints.map((v) => (
        <circle
          key={v.step}
          cx={toX(v.step)}
          cy={toY(v.val_loss)}
          r="4"
          fill="#0891B2"
          stroke="#FFFFFF"
          strokeWidth="1.5"
        />
      ))}
      <text x={padL} y={height - 8} className="fill-slate-500 text-[10px] font-mono">
        Step {minStep}
      </text>
      <text x={width - padR} y={height - 8} textAnchor="end" className="fill-slate-500 text-[10px] font-mono">
        Step {maxStep}
      </text>
    </svg>
  );
}

interface TrainEvalViewProps {
  checkpoints: string[];
  onTrained: () => void;
  layout?: 'split' | 'stacked';
}

export function TrainEvalView({
  checkpoints,
  onTrained,
  layout = 'split',
}: TrainEvalViewProps) {
  const [configName, setConfigName] = useState('small.json');
  const [runName, setRunName] = useState('small_run');
  const [resumeCheckpoint, setResumeCheckpoint] = useState('');
  const [steps, setSteps] = useState(40);
  const [threads, setThreads] = useState(2);
  const [loading, setLoading] = useState(false);
  const [evaluating, setEvaluating] = useState(false);
  const [result, setResult] = useState<TrainEvalResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [rssEntries, setRssEntries] = useState<RssLogEntry[]>([]);
  const [rawLogs, setRawLogs] = useState<RawBackendLog[]>([]);

  const [dsDomain, setDsDomain] = useState<'code' | 'english'>('english');
  const [dsTitle, setDsTitle] = useState('dialogue_custom');
  const [dsContent, setDsContent] = useState('');
  const [dsSaving, setDsSaving] = useState(false);
  const [dsError, setDsError] = useState<string | null>(null);
  const [dsStats, setDsStats] = useState<DatasetStats | null>(null);
  const [customFiles, setCustomFiles] = useState<CustomDatasetFile[]>([]);
  const [dsNotice, setDsNotice] = useState<string | null>(null);

  const eventSourceRef = useRef<EventSource | null>(null);
  const logIdRef = useRef(0);

  useEffect(() => {
    fetch('/api/dataset/custom')
      .then((r) => r.json())
      .then((data) => {
        if (Array.isArray(data.files)) setCustomFiles(data.files);
        if (data.stats) setDsStats(data.stats);
      })
      .catch(() => {
        // ignore initial load error
      });

    return () => {
      eventSourceRef.current?.close();
      eventSourceRef.current = null;
    };
  }, []);

  async function handleAddDataset() {
    if (!dsContent.trim() || dsSaving) return;
    setDsSaving(true);
    setDsError(null);
    setDsNotice(null);
    try {
      const resp = await fetch('/api/dataset/add', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          domain: dsDomain,
          title: dsTitle,
          content: dsContent,
        }),
      });
      const json = await resp.json();
      if (!resp.ok) throw new Error(json.error || 'Failed updating dataset');
      if (Array.isArray(json.files)) setCustomFiles(json.files);
      if (json.stats) setDsStats(json.stats);
      setDsNotice(`Saved ${json.savedFile} and rebuilt dataset splits.`);
      setDsContent('');
      onTrained();
    } catch (e) {
      setDsError((e as Error).message);
    } finally {
      setDsSaving(false);
    }
  }

  async function runPureEvaluation(checkpointPath: string, trainData?: TrainSummary) {
    setEvaluating(true);
    try {
      const resp = await fetch('/api/evaluate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          checkpoint: checkpointPath,
          threads,
        }),
      });
      const evalJson = (await resp.json()) as EvaluationMetrics & { error?: string };
      if (!resp.ok) {
        throw new Error(evalJson.error || 'Evaluation failed');
      }

      const evalLine = `evaluate checkpoint=${checkpointPath} test_loss=${evalJson.test_loss.toFixed(4)} peak_rss_mb=${evalJson.peak_rss_mb.toFixed(4)}`;
      const id = ++logIdRef.current;
      const ts = Date.now();
      const parsed = parseCppRssLogLine(evalLine, id, ts);
      setRawLogs((prev) => [
        ...prev,
        { id, stream: 'stdout', line: evalLine, ts, parsed },
      ]);
      if (parsed) {
        setRssEntries((prev) => [...prev, parsed]);
      }

      setResult((prev) => ({
        train: trainData ?? prev?.train ?? {
          success: true,
          final_step: 0,
          tokens_seen: 0,
          total_time_sec: 0,
          avg_tokens_per_sec: evalJson.eval_tokens_per_sec,
          final_train_loss: evalJson.val_loss,
          best_val_loss: evalJson.val_loss,
          final_val_loss: evalJson.val_loss,
          final_val_perplexity: evalJson.val_perplexity,
          final_val_top1: evalJson.val_top1_acc,
          final_val_top5: evalJson.val_top5_acc,
          peak_rss_mb: evalJson.peak_rss_mb,
          latest_checkpoint: checkpointPath,
          history: [],
        },
        evaluation: evalJson,
      }));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setEvaluating(false);
    }
  }

  function runTrain() {
    eventSourceRef.current?.close();
    eventSourceRef.current = null;

    setLoading(true);
    setError(null);
    setRssEntries([]);
    setRawLogs([]);
    logIdRef.current = 0;

    const params = new URLSearchParams({
      configName,
      steps: String(steps),
      threads: String(threads),
      runName: runName.trim() || 'small_run',
    });
    if (resumeCheckpoint) {
      params.set('resumeCheckpoint', resumeCheckpoint);
    }

    const es = new EventSource(`/api/train/stream?${params.toString()}`);
    eventSourceRef.current = es;

    es.addEventListener('log', (evt) => {
      try {
        const payload = JSON.parse((evt as MessageEvent).data) as {
          stream?: 'stdout' | 'stderr';
          line?: string;
          ts?: number;
        };
        const line = payload.line ?? '';
        if (!line.trim()) return;

        const id = ++logIdRef.current;
        const ts = typeof payload.ts === 'number' ? payload.ts : Date.now();
        const parsed = parseCppRssLogLine(line, id, ts);

        setRawLogs((prev) => [
          ...prev,
          {
            id,
            stream: payload.stream === 'stderr' ? 'stderr' : 'stdout',
            line,
            ts,
            parsed,
          },
        ]);

        if (parsed) {
          setRssEntries((prev) => [...prev, parsed]);
        }
      } catch {
        // Ignore malformed log chunk
      }
    });

    es.addEventListener('done', (evt) => {
      es.close();
      if (eventSourceRef.current === es) {
        eventSourceRef.current = null;
      }
      setLoading(false);

      try {
        const trainSummary = JSON.parse((evt as MessageEvent).data) as TrainSummary;
        setResult({ train: trainSummary, evaluation: null });
        onTrained();
        void runPureEvaluation(trainSummary.latest_checkpoint, trainSummary);
      } catch (e) {
        setError((e as Error).message || 'Failed to parse training summary');
      }
    });

    es.addEventListener('train_error', (evt) => {
      try {
        const payload = JSON.parse((evt as MessageEvent).data) as { error?: string };
        setError(payload.error || 'Training run failed');
      } catch {
        setError('Training run failed');
      } finally {
        es.close();
        if (eventSourceRef.current === es) {
          eventSourceRef.current = null;
        }
        setLoading(false);
      }
    });

    es.onerror = () => {
      if (es.readyState === EventSource.CLOSED) return;
      setError('Lost connection to C++ training log stream');
      es.close();
      if (eventSourceRef.current === es) {
        eventSourceRef.current = null;
      }
      setLoading(false);
    };
  }

  const gridClass =
    layout === 'stacked'
      ? 'space-y-6'
      : 'grid grid-cols-1 lg:grid-cols-[340px_1fr] gap-6 items-start';

  const activeEvalTarget =
    resumeCheckpoint || `models/${runName.trim() || 'small_run'}/latest.kc`;

  return (
    <div className={gridClass}>
      <div className="space-y-6">
        <section className="bg-white border border-slate-200 rounded-md p-5 space-y-4">
          <div className="flex flex-wrap items-baseline justify-between gap-2 pb-2 border-b border-slate-200">
            <div>
              <h2 className="text-base font-semibold text-slate-900">Training Control</h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Pure `/api/train/stream` &amp; `/api/evaluate` endpoints with BPTT + BF16 AdamW.
              </p>
            </div>
          </div>

          <div className={layout === 'stacked' ? 'grid grid-cols-1 sm:grid-cols-2 gap-3' : 'space-y-4'}>
            <label className="block text-xs space-y-1">
              <span className="text-slate-600">Configuration</span>
              <select
                value={configName}
                onChange={(e) => {
                  const next = e.target.value;
                  setConfigName(next);
                  if (!resumeCheckpoint) {
                    setRunName(
                      next === 'base.json'
                        ? 'base_run'
                        : next === 'experimental_swe_en.json'
                          ? 'experimental_swe_en'
                          : 'small_run'
                    );
                  }
                }}
                disabled={loading || Boolean(resumeCheckpoint)}
                className="w-full px-2.5 py-2 font-mono border border-slate-300 rounded bg-white text-slate-900 disabled:bg-slate-100 disabled:opacity-70"
              >
                <option value="small.json">small.json (Sparse Top-4)</option>
                <option value="experimental_swe_en.json">experimental_swe_en.json (SWE + English Lab)</option>
                <option value="base.json">base.json (1.31M Params Sparse Top-4)</option>
                <option value="ablation_a_recurrent.json">ablation_a_recurrent.json</option>
                <option value="ablation_b_dense.json">ablation_b_dense.json</option>
                <option value="ablation_c_sparse_k4.json">ablation_c_sparse_k4.json</option>
                <option value="ablation_d_sparse_k8.json">ablation_d_sparse_k8.json</option>
              </select>
            </label>

            <label className="block text-xs space-y-1">
              <span className="text-slate-600">Initialization / Resume Checkpoint</span>
              <select
                value={resumeCheckpoint}
                onChange={(e) => {
                  const ckpt = e.target.value;
                  setResumeCheckpoint(ckpt);
                  if (ckpt) {
                    const parts = ckpt.split('/');
                    if (parts.length >= 2) setRunName(parts[1]);
                  }
                }}
                disabled={loading}
                className="w-full px-2.5 py-2 font-mono border border-slate-300 rounded bg-white text-slate-900 disabled:opacity-60"
              >
                <option value="">Fresh Random Initialization</option>
                {checkpoints.map((ckpt) => (
                  <option key={ckpt} value={ckpt}>
                    Resume: {ckpt}
                  </option>
                ))}
              </select>
            </label>

            <label className="block text-xs space-y-1">
              <span className="text-slate-600">Output Run Folder (`models/&lt;name&gt;`)</span>
              <input
                type="text"
                value={runName}
                disabled={loading}
                onChange={(e) => setRunName(e.target.value.replace(/[^a-zA-Z0-9_-]/g, ''))}
                placeholder="small_run"
                className="w-full px-2.5 py-1.5 font-mono border border-slate-300 rounded bg-white text-slate-900 disabled:opacity-60"
              />
            </label>

            <div className="grid grid-cols-2 gap-3 text-xs">
              <label className="space-y-1">
                <span className="text-slate-600 block">
                  {resumeCheckpoint ? 'Additional Steps' : 'Steps'}
                </span>
                <input
                  type="number"
                  min={5}
                  max={500}
                  value={steps}
                  disabled={loading}
                  onChange={(e) => setSteps(Number(e.target.value))}
                  className="w-full px-2.5 py-1.5 font-mono tabular-nums border border-slate-300 rounded bg-white text-slate-900 disabled:opacity-60"
                />
              </label>
              <label className="space-y-1">
                <span className="text-slate-600 block">CPU Threads</span>
                <select
                  value={threads}
                  disabled={loading}
                  onChange={(e) => setThreads(Number(e.target.value))}
                  className="w-full px-2.5 py-1.5 font-mono tabular-nums border border-slate-300 rounded bg-white text-slate-900 disabled:opacity-60"
                >
                  <option value={1}>1</option>
                  <option value={2}>2</option>
                  <option value={4}>4</option>
                </select>
              </label>
            </div>
          </div>

          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              disabled={loading || evaluating}
              onClick={runTrain}
              className="flex-1 py-2 px-4 text-sm font-medium text-white bg-blue-600 hover:bg-blue-700 disabled:opacity-50 rounded transition-colors whitespace-nowrap shrink-0"
            >
              {loading
                ? 'Training...'
                : evaluating
                  ? 'Evaluating...'
                  : resumeCheckpoint
                    ? 'Continue Training Run'
                    : 'Start Training Run'}
            </button>

            {checkpoints.includes(activeEvalTarget) && (
              <button
                type="button"
                disabled={loading || evaluating}
                onClick={() => void runPureEvaluation(activeEvalTarget)}
                className="py-2 px-3 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 disabled:opacity-50 rounded transition-colors whitespace-nowrap shrink-0"
              >
                Evaluate
              </button>
            )}
          </div>

          {error && <p className="text-xs text-rose-700">{error}</p>}
        </section>

        <section className="bg-white border border-slate-200 rounded-md p-5 space-y-4">
          <div className="flex items-start justify-between gap-2 pb-3 border-b border-slate-200">
            <div>
              <h2 className="text-base font-semibold text-slate-900">Custom Training Corpus</h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Pure `/api/dataset/add` &amp; `/api/dataset/prepare` ingestion for custom code or dialogue splits.
              </p>
            </div>
            <button
              type="button"
              onClick={() => {
                setDsDomain('english');
                setDsTitle('dialogue_custom');
                setDsContent(DIALOGUE_SAMPLE);
              }}
              className="px-2.5 py-1 text-[11px] font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded whitespace-nowrap shrink-0"
            >
              Insert Sample
            </button>
          </div>

          <div className="grid grid-cols-2 gap-3 text-xs">
            <label className="space-y-1">
              <span className="text-slate-600 block">Domain</span>
              <select
                value={dsDomain}
                onChange={(e) => setDsDomain(e.target.value === 'code' ? 'code' : 'english')}
                disabled={dsSaving}
                className="w-full px-2.5 py-1.5 font-mono border border-slate-300 rounded bg-white text-slate-900"
              >
                <option value="english">english (.txt)</option>
                <option value="code">code (.ts)</option>
              </select>
            </label>
            <label className="space-y-1">
              <span className="text-slate-600 block">Sample Name</span>
              <input
                type="text"
                value={dsTitle}
                onChange={(e) => setDsTitle(e.target.value)}
                disabled={dsSaving}
                placeholder="dialogue_custom"
                className="w-full px-2.5 py-1.5 font-mono border border-slate-300 rounded bg-white text-slate-900"
              />
            </label>
          </div>

          <textarea
            rows={4}
            value={dsContent}
            onChange={(e) => setDsContent(e.target.value)}
            disabled={dsSaving}
            placeholder="Paste TypeScript/JavaScript code, technical explanations, or User:/KenyaCode: dialogue turns..."
            className="w-full p-2.5 font-mono text-xs border border-slate-300 rounded bg-slate-50 text-slate-900"
          />

          <button
            type="button"
            disabled={dsSaving || dsContent.trim().length < 12}
            onClick={handleAddDataset}
            className="w-full py-2 px-4 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 disabled:opacity-50 rounded transition-colors whitespace-nowrap shrink-0"
          >
            {dsSaving ? 'Tokenizing & Rebuilding Splits...' : 'Add & Rebuild Dataset'}
          </button>

          {dsNotice && <p className="text-xs text-emerald-700">{dsNotice}</p>}
          {dsError && <p className="text-xs text-rose-700">{dsError}</p>}

          {dsStats && (
            <div className="pt-2 border-t border-slate-200 text-[11px] font-mono tabular-nums text-slate-600 space-y-1">
              <div>
                Train: {dsStats.train_tokens.toLocaleString()} tok · Val:{' '}
                {dsStats.val_tokens.toLocaleString()} tok · Test:{' '}
                {dsStats.test_tokens.toLocaleString()} tok
              </div>
              {customFiles.length > 0 && (
                <div className="text-slate-500">
                  Custom files: {customFiles.map((f) => f.filename).join(', ')}
                </div>
              )}
            </div>
          )}
        </section>
      </div>

      <div className="space-y-6">
        <section className="bg-white border border-slate-200 rounded-md p-5 space-y-5">
          <div className="flex flex-wrap items-baseline justify-between gap-4 pb-3 border-b border-slate-200">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Training Curve &amp; Held-Out Evaluation
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Blue line: Training cross-entropy · Cyan markers: Validation loss
              </p>
            </div>
            {result && (
              <span className="text-xs font-mono text-slate-600">
                {result.train.latest_checkpoint}
              </span>
            )}
          </div>

          {!result ? (
            <div className="py-12 text-center text-sm text-slate-500">
              Start a training run to inspect step-by-step BPTT loss, perplexity, top-1/top-5 accuracy, and peak RSS RAM.
            </div>
          ) : (
            <>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
                <div>
                  <div className="text-xs text-slate-500">Final Train Loss</div>
                  <div className="text-xl font-semibold font-mono tabular-nums text-slate-900 mt-0.5">
                    {result.train.final_train_loss.toFixed(4)}
                  </div>
                </div>
                <div>
                  <div className="text-xs text-slate-500">Test Loss / PPL</div>
                  <div className="text-xl font-semibold font-mono tabular-nums text-blue-700 mt-0.5">
                    {result.evaluation ? (
                      <>
                        {result.evaluation.test_loss.toFixed(3)}{' '}
                        <span className="text-xs font-normal text-slate-500">
                          ({result.evaluation.test_perplexity.toFixed(1)})
                        </span>
                      </>
                    ) : (
                      <span className="text-sm text-slate-500">Evaluating...</span>
                    )}
                  </div>
                </div>
                <div>
                  <div className="text-xs text-slate-500">Test Top-1 / Top-5</div>
                  <div className="text-xl font-semibold font-mono tabular-nums text-slate-900 mt-0.5">
                    {result.evaluation
                      ? `${(result.evaluation.test_top1_acc * 100).toFixed(1)}% / ${(result.evaluation.test_top5_acc * 100).toFixed(1)}%`
                      : '—'}
                  </div>
                </div>
                <div>
                  <div className="text-xs text-slate-500">Throughput / Peak RSS</div>
                  <div className="text-xl font-semibold font-mono tabular-nums text-slate-900 mt-0.5">
                    {result.train.avg_tokens_per_sec.toFixed(0)} tok/s ·{' '}
                    <span className="text-xs font-normal text-slate-500">
                      {(result.evaluation?.peak_rss_mb ?? result.train.peak_rss_mb).toFixed(1)} MiB
                    </span>
                  </div>
                </div>
              </div>

              <LossCurveSvg history={result.train.history} />

              <div className="grid grid-cols-3 gap-4 pt-2 border-t border-slate-200 text-xs">
                <div>
                  <span className="text-slate-500 block">Code Syntax Balance</span>
                  <span className="font-mono tabular-nums font-semibold text-slate-900">
                    {result.evaluation
                      ? `${(result.evaluation.code_syntax_balance_rate * 100).toFixed(1)}%`
                      : '—'}
                  </span>
                </div>
                <div>
                  <span className="text-slate-500 block">Inference Latency</span>
                  <span className="font-mono tabular-nums font-semibold text-slate-900">
                    {result.evaluation
                      ? `${result.evaluation.inference_ms_per_token.toFixed(3)} ms/tok`
                      : '—'}
                  </span>
                </div>
                <div>
                  <span className="text-slate-500 block">Tokens Processed</span>
                  <span className="font-mono tabular-nums font-semibold text-slate-900">
                    {result.train.tokens_seen.toLocaleString()}
                  </span>
                </div>
              </div>
            </>
          )}
        </section>

        <RssMemoryMonitor
          entries={rssEntries}
          rawLogs={rawLogs}
          isStreaming={loading}
          streamError={error}
        />
      </div>
    </div>
  );
}
