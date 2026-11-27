import { useCallback, useEffect, useState } from 'react';
import { AblationsView } from './components/AblationsView';
import { ArchitectureView } from './components/ArchitectureView';
import { ChatView } from './components/ChatView';
import { ExperimentView } from './components/ExperimentView';
import { InferenceTokenizerView } from './components/InferenceTokenizerView';
import { TrainEvalView } from './components/TrainEvalView';
import { VerificationView } from './components/VerificationView';
import type { OverviewResponse } from './types';

type TabKey =
  | 'architecture'
  | 'verification'
  | 'ablations'
  | 'train'
  | 'chat'
  | 'experiment'
  | 'inference';

const NAV_TABS: Array<{ key: TabKey; label: string; path: string }> = [
  { key: 'architecture', label: 'Architecture', path: '/' },
  { key: 'verification', label: 'Grad Check', path: '/verification' },
  { key: 'ablations', label: 'Ablations', path: '/ablations' },
  { key: 'train', label: 'Train & Eval', path: '/train' },
  { key: 'chat', label: 'Chat', path: '/chat' },
  { key: 'experiment', label: 'Experiment', path: '/experiment' },
  { key: 'inference', label: 'Inference', path: '/inference' },
];

function tabFromPath(pathname: string): TabKey {
  const clean = pathname.replace(/\/+$/, '') || '/';
  const matched = NAV_TABS.find((t) => t.path === clean);
  return matched ? matched.key : 'architecture';
}

export default function App() {
  const [activeTab, setActiveTab] = useState<TabKey>(() =>
    tabFromPath(window.location.pathname)
  );
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [checkpoints, setCheckpoints] = useState<string[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [testRunning, setTestRunning] = useState(false);
  const [testStatus, setTestStatus] = useState<{ passed: boolean; output: string } | null>(null);

  const fetchOverview = useCallback(async () => {
    try {
      const resp = await fetch('/api/overview');
      const data = (await resp.json()) as OverviewResponse & { error?: string };
      if (!resp.ok) throw new Error(data.error || 'Failed loading KenyaCode engine overview');
      setOverview(data);
      setCheckpoints(data.checkpoints ?? []);
      setLoadError(null);
    } catch (err) {
      setLoadError((err as Error).message);
    } finally {
      setLoading(false);
    }
  }, []);

  const refreshCheckpoints = useCallback(async () => {
    try {
      const resp = await fetch('/api/checkpoints');
      const data = (await resp.json()) as { checkpoints?: string[] };
      if (resp.ok && Array.isArray(data.checkpoints)) {
        setCheckpoints(data.checkpoints);
      }
    } catch {
      // Fallback gracefully
    }
  }, []);

  useEffect(() => {
    void fetchOverview();
  }, [fetchOverview]);

  useEffect(() => {
    const onPopState = () => {
      setActiveTab(tabFromPath(window.location.pathname));
    };
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  function navigateTo(tab: TabKey) {
    setActiveTab(tab);
    const entry = NAV_TABS.find((t) => t.key === tab);
    if (entry && window.location.pathname !== entry.path) {
      window.history.pushState(null, '', entry.path);
    }
  }

  async function handleRunTests() {
    setTestRunning(true);
    try {
      const resp = await fetch('/api/tests', { method: 'POST' });
      const data = await resp.json();
      setTestStatus({
        passed: Boolean(data.passed),
        output: data.output || data.error || 'Test execution finished.',
      });
    } catch (err) {
      setTestStatus({
        passed: false,
        output: (err as Error).message,
      });
    } finally {
      setTestRunning(false);
    }
  }

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      <header className="bg-white border-b border-slate-200">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 min-h-14 py-1 sm:py-0 flex flex-wrap items-center justify-between gap-x-6 gap-y-2">
          <a
            href="/"
            onClick={(e) => {
              e.preventDefault();
              navigateTo('architecture');
            }}
            className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            KenyaCode
          </a>

          <nav
            className="order-3 lg:order-2 w-full lg:w-auto flex flex-wrap items-center gap-x-5 gap-y-1 border-t lg:border-t-0 border-slate-100 pt-1 lg:pt-0"
            aria-label="Primary"
          >
            {NAV_TABS.map((tab) => {
              const isActive = activeTab === tab.key;
              return (
                <a
                  key={tab.key}
                  href={tab.path}
                  onClick={(e) => {
                    e.preventDefault();
                    navigateTo(tab.key);
                  }}
                  className={`py-2 lg:py-4 text-sm font-medium border-b-2 transition-colors whitespace-nowrap shrink-0 ${
                    isActive
                      ? 'border-blue-600 text-slate-900'
                      : 'border-transparent text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {tab.label}
                </a>
              );
            })}
          </nav>

          <button
            type="button"
            disabled={testRunning}
            onClick={() => void handleRunTests()}
            className="order-2 lg:order-3 px-4 py-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 disabled:opacity-50 rounded transition-colors whitespace-nowrap shrink-0"
          >
            {testRunning ? 'Running Tests...' : 'Run C++ Tests'}
          </button>
        </div>
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-6 py-6 space-y-6">
        <div className="flex flex-wrap items-baseline justify-between gap-4">
          <div>
            <h1 className="text-xl font-semibold text-slate-900">
              Recurrent Associative Sparse Model Workbench
            </h1>
            <p className="text-xs text-slate-500 mt-1">
              Independent C++20 engine · Target CPU: Intel Core i3-2120 (SSE4.1, No AVX2) · FP32 From-Scratch Training
            </p>
          </div>
          {overview && (
            <div className="text-xs font-mono tabular-nums text-slate-600">
              Base Params: {overview.baseInspect.breakdown.total_params.toLocaleString()} · Checkpoints:{' '}
              {checkpoints.length}
            </div>
          )}
        </div>

        {testStatus && (
          <section className="bg-white border border-slate-200 rounded-md p-4 space-y-2">
            <div className="flex items-center justify-between">
              <span
                className={`text-xs font-semibold ${
                  testStatus.passed ? 'text-emerald-700' : 'text-rose-700'
                }`}
              >
                {testStatus.passed ? 'C++20 Test Suite Passed' : 'C++20 Test Suite Failed'}
              </span>
              <button
                type="button"
                onClick={() => setTestStatus(null)}
                className="text-xs text-slate-500 hover:text-slate-900"
              >
                Dismiss
              </button>
            </div>
            <pre className="p-3 bg-slate-50 border border-slate-200 rounded font-mono text-xs text-slate-700 whitespace-pre-wrap max-h-48 overflow-y-auto">
              {testStatus.output}
            </pre>
          </section>
        )}

        {loading ? (
          <div className="bg-white border border-slate-200 rounded-md p-8 text-sm text-slate-500">
            Loading C++20 engine configuration...
          </div>
        ) : loadError || !overview ? (
          <div className="bg-rose-50 border border-rose-200 rounded-md p-6 text-sm text-rose-800">
            {loadError || 'Unable to inspect KenyaCode binary.'}
          </div>
        ) : (
          <>
            {activeTab === 'architecture' && (
              <ArchitectureView
                initialInspect={overview.baseInspect}
                datasetStats={overview.datasetStats}
              />
            )}
            {activeTab === 'verification' && <VerificationView />}
            {activeTab === 'ablations' && <AblationsView />}
            {activeTab === 'train' && (
              <TrainEvalView
                checkpoints={checkpoints}
                onTrained={refreshCheckpoints}
                layout="split"
              />
            )}
            {activeTab === 'chat' && (
              <ChatView
                checkpoints={checkpoints}
                onRefreshCheckpoints={refreshCheckpoints}
                layout="split"
              />
            )}
            {activeTab === 'experiment' && (
              <ExperimentView
                checkpoints={checkpoints}
                onRefreshCheckpoints={refreshCheckpoints}
              />
            )}
            {activeTab === 'inference' && (
              <InferenceTokenizerView checkpoints={checkpoints} />
            )}
          </>
        )}
      </main>
    </div>
  );
}
