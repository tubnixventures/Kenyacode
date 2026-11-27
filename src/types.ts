export interface ComponentParam {
  component: string;
  shape: string;
  params: number;
  bytes: number;
}

export interface InspectResult {
  name: string;
  from_checkpoint: boolean;
  sse41_supported: boolean;
  model: {
    vocab_size: number;
    embed_dim: number;
    hidden_dim: number;
    memory_slots: number;
    key_dim: number;
    value_dim: number;
    top_k: number;
    memory_mode: string;
  };
  breakdown: {
    embedding_params: number;
    recurrent_params: number;
    memory_params: number;
    output_params: number;
    total_params: number;
    weight_bytes: number;
    gradient_bytes: number;
    optimizer_state_bytes: number;
    batch_activation_bytes: number;
    total_estimated_ram_bytes: number;
    components: ComponentParam[];
  };
}

export interface DatasetStats {
  total_files_seen: number;
  files_kept: number;
  files_corrupted_skipped: number;
  files_duplicate_skipped: number;
  secrets_redacted: number;
  swe_bytes: number;
  english_bytes: number;
  swe_percent: number;
  english_percent: number;
  train_tokens: number;
  val_tokens: number;
  test_tokens: number;
  seq_len: number;
  train_sequences: number;
  val_sequences: number;
  test_sequences: number;
}

export interface OverviewResponse {
  binaryReady: boolean;
  baseInspect: InspectResult;
  smallInspect: InspectResult;
  datasetStats: DatasetStats | null;
  checkpoints: string[];
}

export interface GradCheckEntry {
  tensor: string;
  checked: number;
  max_abs_err: number;
  max_rel_err: number;
  passed: boolean;
}

export interface GradCheckResult {
  mode: string;
  all_passed: boolean;
  optimizer_check_passed: boolean;
  entries: GradCheckEntry[];
}

export interface BenchResult {
  sse41_supported: boolean;
  threads: number;
  scalar_dot_ms: number;
  sse41_dot_ms: number;
  scalar_matvec_ms: number;
  sse41_matvec_ms: number;
  scalar_forward_tok_s: number;
  sse41_forward_tok_s: number;
  max_numerical_diff: number;
}

export interface AblationExperiment {
  name: string;
  memory_mode: string;
  top_k: number;
  total_params: number;
  final_train_loss: number;
  val_loss: number;
  val_perplexity: number;
  val_top1_acc: number;
  val_top5_acc: number;
  acc_per_100k_params: number;
  acc_per_train_sec: number;
  train_time_sec: number;
  inference_tok_per_sec: number;
  peak_rss_mb: number;
}

export interface AblationResponse {
  steps: number;
  experiments: AblationExperiment[];
}

export interface TrainHistoryPoint {
  step: number;
  lr: number;
  train_loss: number;
  grad_norm: number;
  tokens_per_sec: number;
  val_loss: number;
  val_perplexity: number;
  val_top1: number;
  rss_mb?: number;
  peak_rss_mb?: number;
}

export interface RssLogEntry {
  id: number;
  step: number | null;
  totalSteps: number | null;
  rssMb: number;
  peakRssMb: number;
  trainLoss: number | null;
  tokensPerSec: number | null;
  phase: 'train' | 'eval';
  rawLine: string;
  ts: number;
}

export interface TrainSummary {
  success: boolean;
  final_step: number;
  tokens_seen: number;
  total_time_sec: number;
  avg_tokens_per_sec: number;
  final_train_loss: number;
  best_val_loss: number;
  final_val_loss: number;
  final_val_perplexity: number;
  final_val_top1: number;
  final_val_top5: number;
  peak_rss_mb: number;
  latest_checkpoint: string;
  history: TrainHistoryPoint[];
}

export interface EvaluationMetrics {
  val_loss: number;
  val_perplexity: number;
  val_top1_acc: number;
  val_top5_acc: number;
  test_loss: number;
  test_perplexity: number;
  test_top1_acc: number;
  test_top5_acc: number;
  code_syntax_balance_rate: number;
  english_coherence_score: number;
  eval_tokens_per_sec: number;
  inference_ms_per_token: number;
  peak_rss_mb: number;
}

export interface TrainEvalResponse {
  train: TrainSummary;
  evaluation: EvaluationMetrics | null;
}

export interface GenerateResponse {
  prompt: string;
  generated_text: string;
  prompt_token_count: number;
  prompt_char_count?: number;
  generated_token_count: number;
  elapsed_ms: number;
  tokens_per_sec: number;
  ms_per_token: number;
  peak_rss_mb?: number;
}

export interface TokenizeResponse {
  token_count: number;
  ids: number[];
  pieces: string[];
}

export interface ChatTurn {
  role: 'user' | 'assistant';
  content: string;
}

export interface ChatResponse {
  reply: string;
  raw_generated_text: string;
  formatted_prompt: string;
  checkpoint: string;
  precision: 'int8' | 'fp32';
  prompt_token_count: number;
  prompt_char_count?: number;
  generated_token_count: number;
  elapsed_ms: number;
  tokens_per_sec: number;
  ms_per_token: number;
  peak_rss_mb?: number;
}

