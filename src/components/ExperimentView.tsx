import { ChatView } from './ChatView';
import { TrainEvalView } from './TrainEvalView';

interface ExperimentViewProps {
  checkpoints: string[];
  onRefreshCheckpoints: () => Promise<void> | void;
}

export function ExperimentView({
  checkpoints,
  onRefreshCheckpoints,
}: ExperimentViewProps) {
  return (
    <div className="space-y-6">
      <div className="bg-white border border-slate-200 rounded-md px-5 py-3.5 flex flex-wrap items-baseline justify-between gap-4">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Experiment Workbench
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Two independent UIs on one workspace: Training uses pure `/api/train/*`, `/api/evaluate`, and `/api/dataset/*` endpoints; Chat uses pure `/api/chat` and `/api/checkpoints`.
          </p>
        </div>
        <span className="text-xs font-mono tabular-nums text-slate-600">
          {checkpoints.length} checkpoint{checkpoints.length === 1 ? '' : 's'} available
        </span>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6 items-start">
        <div className="space-y-2">
          <div className="text-xs font-medium text-slate-600">
            01. Training &amp; Corpus Pipeline
          </div>
          <TrainEvalView
            checkpoints={checkpoints}
            onTrained={onRefreshCheckpoints}
            layout="stacked"
          />
        </div>

        <div className="space-y-2">
          <div className="text-xs font-medium text-slate-600">
            02. Interactive Chat Testing
          </div>
          <ChatView
            checkpoints={checkpoints}
            onRefreshCheckpoints={onRefreshCheckpoints}
            layout="stacked"
          />
        </div>
      </div>
    </div>
  );
}
