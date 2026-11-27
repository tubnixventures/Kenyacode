import { useEffect, useRef } from 'react';
import type { RssLogEntry } from '../types';

export interface RawBackendLog {
  id: number;
  stream: 'stdout' | 'stderr';
  line: string;
  ts: number;
  parsed: RssLogEntry | null;
}

export function parseCppRssLogLine(
  line: string,
  id: number,
  ts: number
): RssLogEntry | null {
  const trimmed = line.trim();
  if (!trimmed) return null;

  const rssMatch = trimmed.match(/\brss_mb=([0-9]+(?:\.[0-9]+)?)/);
  const peakMatch = trimmed.match(/\bpeak_rss_mb=([0-9]+(?:\.[0-9]+)?)/);
  const peakFallbackMatch = trimmed.match(/Peak RSS:\s*([0-9]+(?:\.[0-9]+)?)\s*MiB/i);

  const parsedRss = rssMatch ? Number(rssMatch[1]) : null;
  const parsedPeak = peakMatch
    ? Number(peakMatch[1])
    : peakFallbackMatch
      ? Number(peakFallbackMatch[1])
      : null;

  if (
    (parsedRss === null || !Number.isFinite(parsedRss)) &&
    (parsedPeak === null || !Number.isFinite(parsedPeak))
  ) {
    return null;
  }

  const rssMb = parsedRss !== null && Number.isFinite(parsedRss) ? parsedRss : (parsedPeak as number);
  const peakRssMb =
    parsedPeak !== null && Number.isFinite(parsedPeak) ? Math.max(parsedPeak, rssMb) : rssMb;

  const stepMatch = trimmed.match(/\bstep=(\d+)(?:\/(\d+))?/);
  const lossMatch = trimmed.match(/\b(?:loss|test_loss)=([0-9]+(?:\.[0-9]+)?)/);
  const tpsMatch = trimmed.match(/\btok\/s=([0-9]+(?:\.[0-9]+)?)/);

  const isEval = trimmed.startsWith('evaluate ') || peakFallbackMatch !== null;

  return {
    id,
    step: stepMatch ? Number(stepMatch[1]) : null,
    totalSteps: stepMatch?.[2] ? Number(stepMatch[2]) : null,
    rssMb,
    peakRssMb,
    trainLoss: lossMatch ? Number(lossMatch[1]) : null,
    tokensPerSec: tpsMatch ? Number(tpsMatch[1]) : null,
    phase: isEval ? 'eval' : 'train',
    rawLine: trimmed,
    ts,
  };
}

function RssTimelineSvg({ entries }: { entries: RssLogEntry[] }) {
  if (entries.length === 0) {
    return (
      <div className="h-44 border border-dashed border-slate-200 rounded bg-slate-50 flex items-center justify-center text-xs text-slate-500">
        Waiting for C++ backend log samples (`rss_mb` / `peak_rss_mb`)...
      </div>
    );
  }

  const width = 680;
  const height = 188;
  const padL = 52;
  const padR = 16;
  const padT = 16;
  const padB = 26;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const allVals = entries.flatMap((e) => [e.rssMb, e.peakRssMb]);
  const rawMin = Math.min(...allVals);
  const rawMax = Math.max(...allVals);
  const minVal = Math.max(0, rawMin - Math.max(0.25, (rawMax - rawMin) * 0.2));
  const maxVal = rawMax + Math.max(0.25, (rawMax - rawMin) * 0.15);
  const valSpan = Math.max(0.5, maxVal - minVal);

  const count = entries.length;
  const toX = (idx: number) =>
    count === 1 ? padL + plotW / 2 : padL + (idx / (count - 1)) * plotW;
  const toY = (mb: number) => padT + (1 - (mb - minVal) / valSpan) * plotH;

  const rssPoints = entries.map((e, i) => `${toX(i).toFixed(1)},${toY(e.rssMb).toFixed(1)}`);
  const rssPath =
    entries.length >= 2
      ? entries
          .map((e, i) => `${i === 0 ? 'M' : 'L'} ${toX(i).toFixed(1)} ${toY(e.rssMb).toFixed(1)}`)
          .join(' ')
      : '';
  const areaPath =
    entries.length >= 2
      ? `M ${toX(0).toFixed(1)} ${(padT + plotH).toFixed(1)} L ${rssPoints.join(' L ')} L ${toX(count - 1).toFixed(1)} ${(padT + plotH).toFixed(1)} Z`
      : '';
  const peakPath =
    entries.length >= 2
      ? entries
          .map((e, i) => `${i === 0 ? 'M' : 'L'} ${toX(i).toFixed(1)} ${toY(e.peakRssMb).toFixed(1)}`)
          .join(' ')
      : '';

  const firstLabel =
    entries[0].step !== null ? `Step ${entries[0].step}` : `Sample 1`;
  const lastEntry = entries[entries.length - 1];
  const lastLabel =
    lastEntry.phase === 'eval'
      ? 'Eval'
      : lastEntry.step !== null
        ? `Step ${lastEntry.step}`
        : `Sample ${count}`;

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="w-full h-auto border border-slate-200 rounded bg-slate-50"
      role="img"
      aria-label="Real-time RSS and Peak HWM memory chart"
    >
      {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
        const y = padT + frac * plotH;
        const val = maxVal - frac * valSpan;
        return (
          <g key={frac}>
            <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#E2E8F0" strokeWidth="1" />
            <text
              x={padL - 6}
              y={y + 3.5}
              textAnchor="end"
              className="fill-slate-500 text-[10px] font-mono"
            >
              {val.toFixed(1)}
            </text>
          </g>
        );
      })}

      {areaPath && <path d={areaPath} fill="rgba(5, 150, 105, 0.10)" />}
      {peakPath && (
        <path
          d={peakPath}
          fill="none"
          stroke="#D97706"
          strokeWidth="1.5"
          strokeDasharray="4 3"
        />
      )}
      {rssPath && <path d={rssPath} fill="none" stroke="#059669" strokeWidth="2" />}

      {entries.map((entry, idx) => {
        const cx = toX(idx);
        const cy = toY(entry.rssMb);
        const isLast = idx === entries.length - 1;
        return (
          <circle
            key={entry.id}
            cx={cx}
            cy={cy}
            r={isLast ? 3.5 : 2}
            fill={entry.phase === 'eval' ? '#2563EB' : '#059669'}
            stroke="#FFFFFF"
            strokeWidth="1"
          />
        );
      })}

      <text x={padL} y={height - 7} className="fill-slate-500 text-[10px] font-mono">
        {firstLabel}
      </text>
      <text
        x={width / 2}
        y={height - 7}
        textAnchor="middle"
        className="fill-slate-400 text-[10px] font-mono"
      >
        MiB (Green: Live VmRSS · Dashed Amber: Peak VmHWM)
      </text>
      <text
        x={width - padR}
        y={height - 7}
        textAnchor="end"
        className="fill-slate-500 text-[10px] font-mono"
      >
        {lastLabel}
      </text>
    </svg>
  );
}

interface RssMemoryMonitorProps {
  entries: RssLogEntry[];
  rawLogs: RawBackendLog[];
  isStreaming: boolean;
  streamError: string | null;
}

export function RssMemoryMonitor({
  entries,
  rawLogs,
  isStreaming,
  streamError,
}: RssMemoryMonitorProps) {
  const logContainerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (logContainerRef.current) {
      logContainerRef.current.scrollTop = logContainerRef.current.scrollHeight;
    }
  }, [rawLogs.length]);

  const latest = entries.length > 0 ? entries[entries.length - 1] : null;
  const first = entries.length > 0 ? entries[0] : null;
  const maxPeak =
    entries.length > 0 ? Math.max(...entries.map((e) => e.peakRssMb)) : null;
  const deltaRss =
    latest && first ? latest.rssMb - first.rssMb : null;

  const statusText = streamError
    ? 'Stream Error'
    : isStreaming
      ? 'Streaming C++ Logs'
      : entries.length > 0
        ? 'Complete'
        : 'Idle';

  const statusColor = streamError
    ? 'text-rose-700'
    : isStreaming
      ? 'text-emerald-700'
      : 'text-slate-600';

  return (
    <section className="bg-white border border-slate-200 rounded-md p-5 space-y-4">
      <div className="flex flex-wrap items-baseline justify-between gap-4 pb-3 border-b border-slate-200">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Real-Time RSS Memory Monitor
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Parses live VmRSS &amp; VmHWM footprint lines directly from C++ backend stdout logs
          </p>
        </div>
        <span className={`text-xs font-mono font-medium ${statusColor}`}>
          {statusText}
        </span>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
        <div>
          <div className="text-xs text-slate-500">Current VmRSS</div>
          <div className="text-xl font-semibold font-mono text-emerald-700 mt-0.5">
            {latest ? `${latest.rssMb.toFixed(2)} MiB` : '—'}
          </div>
        </div>
        <div>
          <div className="text-xs text-slate-500">Peak VmHWM</div>
          <div className="text-xl font-semibold font-mono text-slate-900 mt-0.5">
            {maxPeak !== null ? `${maxPeak.toFixed(2)} MiB` : '—'}
          </div>
        </div>
        <div>
          <div className="text-xs text-slate-500">Session RSS Delta</div>
          <div className="text-xl font-semibold font-mono text-slate-900 mt-0.5">
            {deltaRss !== null
              ? `${deltaRss >= 0 ? '+' : ''}${deltaRss.toFixed(2)} MiB`
              : '—'}
          </div>
        </div>
        <div>
          <div className="text-xs text-slate-500">Parsed Log Samples</div>
          <div className="text-xl font-semibold font-mono text-slate-900 mt-0.5">
            {entries.length}
            {latest?.step !== null && latest?.step !== undefined && (
              <span className="text-xs font-normal text-slate-500 ml-1.5">
                (step {latest.step}
                {latest.totalSteps ? `/${latest.totalSteps}` : ''})
              </span>
            )}
          </div>
        </div>
      </div>

      <RssTimelineSvg entries={entries} />

      <div className="space-y-1.5">
        <div className="flex items-center justify-between text-xs text-slate-500">
          <span>C++ Backend Log Stream</span>
          <span className="font-mono">{rawLogs.length} lines captured</span>
        </div>
        <div
          ref={logContainerRef}
          className="max-h-44 overflow-y-auto border border-slate-200 rounded bg-slate-950 text-slate-200 p-3 font-mono text-[11px] leading-relaxed space-y-1"
        >
          {rawLogs.length === 0 ? (
            <div className="text-slate-500">
              No training logs yet. Start a training run to stream and parse live RSS footprints.
            </div>
          ) : (
            rawLogs.slice(-80).map((log) => (
              <div
                key={log.id}
                className="flex items-start justify-between gap-3 border-b border-slate-900/80 pb-1 last:border-b-0 last:pb-0"
              >
                <span
                  className={`break-all ${
                    log.stream === 'stderr' ? 'text-rose-300' : 'text-slate-200'
                  }`}
                >
                  {log.line}
                </span>
                {log.parsed && (
                  <span className="shrink-0 text-emerald-400">
                    {log.parsed.rssMb.toFixed(2)} / {log.parsed.peakRssMb.toFixed(2)} MiB
                  </span>
                )}
              </div>
            ))
          )}
        </div>
      </div>
    </section>
  );
}
