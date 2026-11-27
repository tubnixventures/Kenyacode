import express from 'express';
import { execFile, spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { promisify } from 'node:util';
import { createServer as createViteServer } from 'vite';

const execFileAsync = promisify(execFile);
const KC_DIR = path.resolve(process.cwd(), 'kenyacode');
const KC_BIN = path.join(KC_DIR, 'build', 'kenyacode');

const ALLOWED_CONFIGS = new Set([
  'base.json',
  'small.json',
  'experimental_swe_en.json',
  'ablation_a_recurrent.json',
  'ablation_b_dense.json',
  'ablation_c_sparse_k4.json',
  'ablation_d_sparse_k8.json',
]);

async function runKc(args: string[], timeoutMs = 60000): Promise<string> {
  const { stdout } = await execFileAsync(KC_BIN, args, {
    cwd: KC_DIR,
    timeout: timeoutMs,
    maxBuffer: 8 * 1024 * 1024,
  });
  return stdout;
}

async function runKcJson<T = unknown>(args: string[], timeoutMs = 60000): Promise<T> {
  const out = await runKc([...args, '--json'], timeoutMs);
  return JSON.parse(out) as T;
}

function clampInt(val: unknown, min: number, max: number, fallback: number): number {
  const n = Number(val);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, Math.round(n)));
}

function clampFloat(val: unknown, min: number, max: number, fallback: number): number {
  const n = Number(val);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '12mb' }));

  function listAvailableCheckpoints(): string[] {
    const modelsDir = path.join(KC_DIR, 'models');
    const checkpoints: string[] = [];
    if (!fs.existsSync(modelsDir)) return checkpoints;
    for (const entry of fs.readdirSync(modelsDir, { withFileTypes: true })) {
      if (!entry.isDirectory()) continue;
      const latest = path.join(modelsDir, entry.name, 'latest.kc');
      if (fs.existsSync(latest)) {
        checkpoints.push(`models/${entry.name}/latest.kc`);
      }
      const best = path.join(modelsDir, entry.name, 'best.kc');
      if (fs.existsSync(best)) {
        checkpoints.push(`models/${entry.name}/best.kc`);
      }
    }
    return checkpoints;
  }

  app.get('/api/checkpoints', (_req, res) => {
    try {
      res.json({ checkpoints: listAvailableCheckpoints() });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.get('/api/overview', async (_req, res) => {
    try {
      const [baseInspect, smallInspect] = await Promise.all([
        runKcJson(['inspect', '--config', 'configs/base.json']),
        runKcJson(['inspect', '--config', 'configs/small.json']),
      ]);

      let datasetStats: unknown = null;
      const dsStatsPath = path.join(KC_DIR, 'data', 'processed', 'dataset_stats.json');
      if (fs.existsSync(dsStatsPath)) {
        datasetStats = JSON.parse(fs.readFileSync(dsStatsPath, 'utf-8'));
      }

      res.json({
        binaryReady: fs.existsSync(KC_BIN),
        baseInspect,
        smallInspect,
        datasetStats,
        checkpoints: listAvailableCheckpoints(),
      });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.post('/api/inspect', async (req, res) => {
    try {
      const body = req.body ?? {};
      if (typeof body.configName === 'string' && ALLOWED_CONFIGS.has(body.configName)) {
        const result = await runKcJson(['inspect', '--config', `configs/${body.configName}`]);
        res.json(result);
        return;
      }

      const allowedModes = new Set(['none', 'dense', 'sparse_topk']);
      const mode = allowedModes.has(body.memory_mode) ? body.memory_mode : 'sparse_topk';
      const customCfg = {
        name: 'custom_capacity_probe',
        model: {
          vocab_size: clampInt(body.vocab_size, 262, 65536, 8192),
          embed_dim: clampInt(body.embed_dim, 8, 1024, 128),
          hidden_dim: clampInt(body.hidden_dim, 8, 1024, 192),
          recurrent_layers: 1,
          memory_slots: mode === 'none' ? 0 : clampInt(body.memory_slots, 1, 2048, 128),
          key_dim: clampInt(body.key_dim, 4, 256, 48),
          value_dim: clampInt(body.value_dim, 4, 256, 48),
          top_k: mode === 'none' ? 0 : clampInt(body.top_k, 1, 2048, 4),
          memory_mode: mode,
          retrieval_temperature: clampFloat(body.retrieval_temperature, 0.05, 10.0, 1.0),
          tied_embeddings: true,
          pad_id: 0,
          bos_id: 1,
          eos_id: 2,
        },
        training: {
          batch_size: clampInt(body.batch_size, 1, 64, 4),
          seq_len: clampInt(body.seq_len, 8, 512, 64),
        },
      };

      const tmpPath = path.join('/tmp', `kc_probe_${Date.now()}_${Math.random().toString(36).slice(2)}.json`);
      fs.writeFileSync(tmpPath, JSON.stringify(customCfg, null, 2));
      try {
        const result = await runKcJson(['inspect', '--config', tmpPath]);
        res.json(result);
      } finally {
        fs.rmSync(tmpPath, { force: true });
      }
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.post('/api/gradcheck', async (req, res) => {
    try {
      const allowedModes = new Set(['none', 'dense', 'sparse_topk']);
      const mode = allowedModes.has(req.body?.mode) ? req.body.mode : 'sparse_topk';
      const result = await runKcJson(['gradcheck', '--mode', mode]);
      res.json(result);
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.post('/api/bench', async (req, res) => {
    try {
      const iters = clampInt(req.body?.iters, 5, 100, 25);
      const threads = clampInt(req.body?.threads, 1, 4, 2);
      const result = await runKcJson(['bench', '--iters', String(iters), '--threads', String(threads)]);
      res.json(result);
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.post('/api/ablate', async (req, res) => {
    try {
      const steps = clampInt(req.body?.steps, 5, 80, 20);
      const threads = clampInt(req.body?.threads, 1, 4, 2);
      const result = await runKcJson(
        [
          'ablate',
          '--data',
          'data/processed',
          '--tokenizer',
          'data/processed/vocab.kctok',
          '--steps',
          String(steps),
          '--threads',
          String(threads),
        ],
        120000
      );
      res.json(result);
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  const CKPT_PATTERN = /^models\/[a-zA-Z0-9_-]+\/(latest|best)\.kc$/;

  async function resolveTrainingTarget(opts: {
    configName: unknown;
    steps: unknown;
    threads: unknown;
    runName: unknown;
    resumeCheckpoint: unknown;
  }) {
    const configName = ALLOWED_CONFIGS.has(opts.configName as string)
      ? (opts.configName as string)
      : 'small.json';
    const steps = clampInt(opts.steps, 5, 500, 40);
    const threads = clampInt(opts.threads, 1, 4, 2);

    const safeRun =
      typeof opts.runName === 'string' && /^[a-zA-Z0-9_-]{2,40}$/.test(opts.runName)
        ? opts.runName
        : configName === 'base.json'
          ? 'base_run'
          : configName === 'experimental_swe_en.json'
            ? 'experimental_swe_en'
            : 'small_run';
    const outDir = `models/${safeRun}`;

    let resumeCkpt = '';
    let maxSteps = steps;
    if (
      typeof opts.resumeCheckpoint === 'string' &&
      CKPT_PATTERN.test(opts.resumeCheckpoint) &&
      fs.existsSync(path.join(KC_DIR, opts.resumeCheckpoint))
    ) {
      resumeCkpt = opts.resumeCheckpoint;
      try {
        const ckptInfo = await runKcJson<{ checkpoint?: { step?: number } }>([
          'inspect',
          '--checkpoint',
          resumeCkpt,
        ]);
        const currentStep = Number(ckptInfo?.checkpoint?.step ?? 0);
        if (Number.isFinite(currentStep) && currentStep > 0) {
          maxSteps = currentStep + steps;
        }
      } catch {
        maxSteps = steps;
      }
    }

    const args = [
      'train',
      '--config',
      `configs/${configName}`,
      '--data',
      'data/processed',
      '--tokenizer',
      'data/processed/vocab.kctok',
      '--out-dir',
      outDir,
      '--max-steps',
      String(maxSteps),
      '--threads',
      String(threads),
    ];
    if (resumeCkpt) {
      args.push('--resume', resumeCkpt);
    }

    return { configName, steps, maxSteps, threads, outDir, resumeCkpt, args };
  }

  app.post('/api/train', async (req, res) => {
    try {
      const target = await resolveTrainingTarget({
        configName: req.body?.configName,
        steps: req.body?.steps,
        threads: req.body?.threads,
        runName: req.body?.runName,
        resumeCheckpoint: req.body?.resumeCheckpoint,
      });

      const trainOut = await runKcJson(target.args, 180000);
      res.json(trainOut);
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.post('/api/evaluate', async (req, res) => {
    try {
      const reqCkpt = typeof req.body?.checkpoint === 'string' ? req.body.checkpoint : '';
      const ckptRel = CKPT_PATTERN.test(reqCkpt) ? reqCkpt : 'models/small_run/latest.kc';
      if (!fs.existsSync(path.join(KC_DIR, ckptRel))) {
        res.status(400).json({ error: `Checkpoint not found: ${ckptRel}` });
        return;
      }

      const threads = clampInt(req.body?.threads, 1, 4, 2);
      const seqLen = clampInt(req.body?.seqLen, 8, 256, 48);

      const evalOut = await runKcJson([
        'evaluate',
        '--checkpoint',
        ckptRel,
        '--tokenizer',
        'data/processed/vocab.kctok',
        '--data',
        'data/processed',
        '--seq-len',
        String(seqLen),
        '--threads',
        String(threads),
      ]);
      res.json(evalOut);
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.get('/api/train/stream', async (req, res) => {
    res.setHeader('Content-Type', 'text/event-stream');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');
    res.flushHeaders?.();

    const sendEvent = (event: string, data: unknown) => {
      if (res.writableEnded) return;
      res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
    };

    const target = await resolveTrainingTarget({
      configName: req.query?.configName,
      steps: req.query?.steps,
      threads: req.query?.threads,
      runName: req.query?.runName,
      resumeCheckpoint: req.query?.resumeCheckpoint,
    });
    const outDir = target.outDir;
    const steps = target.maxSteps;
    const threads = target.threads;
    const args = target.args;

    const child = spawn(KC_BIN, args, { cwd: KC_DIR });
    let closed = false;
    let stdoutBuf = '';
    let stderrBuf = '';

    req.on('close', () => {
      closed = true;
      if (!child.killed) {
        child.kill('SIGTERM');
      }
    });

    const flushLines = (chunk: Buffer, isErr: boolean) => {
      const text = chunk.toString('utf8');
      if (isErr) {
        stderrBuf += text;
        const lines = stderrBuf.split(/\r?\n/);
        stderrBuf = lines.pop() ?? '';
        for (const line of lines) {
          if (line.trim()) sendEvent('log', { stream: 'stderr', line, ts: Date.now() });
        }
      } else {
        stdoutBuf += text;
        const lines = stdoutBuf.split(/\r?\n/);
        stdoutBuf = lines.pop() ?? '';
        for (const line of lines) {
          if (line.trim()) sendEvent('log', { stream: 'stdout', line, ts: Date.now() });
        }
      }
    };

    child.stdout.on('data', (chunk: Buffer) => flushLines(chunk, false));
    child.stderr.on('data', (chunk: Buffer) => flushLines(chunk, true));

    child.on('error', (err) => {
      sendEvent('train_error', { error: err.message });
      if (!res.writableEnded) res.end();
    });

    child.on('close', async (code) => {
      if (stdoutBuf.trim()) sendEvent('log', { stream: 'stdout', line: stdoutBuf.trim(), ts: Date.now() });
      if (stderrBuf.trim()) sendEvent('log', { stream: 'stderr', line: stderrBuf.trim(), ts: Date.now() });
      if (closed) return;

      if (code !== 0) {
        sendEvent('train_error', { error: `Training process exited with code ${code ?? 'unknown'}` });
        if (!res.writableEnded) res.end();
        return;
      }

      try {
        const metricsPath = path.join(KC_DIR, outDir, 'metrics.jsonl');
        const history: Array<Record<string, unknown>> = [];
        if (fs.existsSync(metricsPath)) {
          const raw = fs.readFileSync(metricsPath, 'utf8');
          for (const line of raw.split(/\r?\n/)) {
            if (!line.trim()) continue;
            try {
              history.push(JSON.parse(line) as Record<string, unknown>);
            } catch {
              // ignore malformed partial line
            }
          }
        }

        const last = history[history.length - 1] ?? {};
        const validVals = history
          .map((h) => Number(h.val_loss))
          .filter((v) => Number.isFinite(v) && v >= 0);
        const bestValLoss = validVals.length > 0 ? Math.min(...validVals) : -1;
        const lastVal = [...history].reverse().find((h) => Number(h.val_loss) >= 0) ?? {};

        const tpsVals = history
          .map((h) => Number(h.tokens_per_sec))
          .filter((v) => Number.isFinite(v) && v > 0);
        const avgTps =
          tpsVals.length > 0 ? tpsVals.reduce((a, b) => a + b, 0) / tpsVals.length : 0;

        let tokensSeen = 0;
        let ckptBestVal = bestValLoss;
        if (history.length > 0) {
          try {
            const ckptInspect = await runKcJson<{
              checkpoint?: { tokens_seen?: number; best_val_loss?: number };
            }>(['inspect', '--checkpoint', `${outDir}/latest.kc`]);
            tokensSeen = Number(ckptInspect?.checkpoint?.tokens_seen ?? 0);
            if (
              typeof ckptInspect?.checkpoint?.best_val_loss === 'number' &&
              ckptInspect.checkpoint.best_val_loss < 1e8
            ) {
              ckptBestVal = ckptInspect.checkpoint.best_val_loss;
            }
          } catch {
            tokensSeen = 0;
          }
        }

        const trainSummary = {
          success: true,
          final_step: Number(last.step ?? steps),
          tokens_seen: tokensSeen,
          total_time_sec: 0,
          avg_tokens_per_sec: avgTps,
          final_train_loss: Number(last.train_loss ?? 0),
          best_val_loss: ckptBestVal,
          final_val_loss: Number(lastVal.val_loss ?? -1),
          final_val_perplexity: Number(lastVal.val_perplexity ?? -1),
          final_val_top1: Number(lastVal.val_top1 ?? -1),
          final_val_top5: Number(lastVal.val_top5 ?? -1),
          peak_rss_mb: Number(last.peak_rss_mb ?? 0),
          latest_checkpoint: `${outDir}/latest.kc`,
          history,
        };

        sendEvent('done', trainSummary);
      } catch (err) {
        sendEvent('train_error', { error: (err as Error).message });
      } finally {
        if (!res.writableEnded) res.end();
      }
    });
  });

  async function runGenerateWithPrompt(
    promptText: string,
    opts: {
      ckptRel: string;
      maxTokens: number;
      temp: number;
      topK: number;
      topP: number;
      repPenalty: number;
      greedy: boolean;
      useInt8: boolean;
      seed: number;
    }
  ) {
    let tmpPromptFile = '';
    const args = [
      'generate',
      '--checkpoint',
      opts.ckptRel,
      '--tokenizer',
      'data/processed/vocab.kctok',
    ];
    if (promptText.length > 16384) {
      tmpPromptFile = path.join(
        '/tmp',
        `kc_prompt_${Date.now()}_${Math.random().toString(36).slice(2)}.txt`
      );
      fs.writeFileSync(tmpPromptFile, promptText, 'utf8');
      args.push('--prompt-file', tmpPromptFile);
    } else {
      args.push('--prompt', promptText);
    }
    args.push(
      '--max-tokens',
      String(opts.maxTokens),
      '--temp',
      String(opts.temp),
      '--top-k',
      String(opts.topK),
      '--top-p',
      String(opts.topP),
      '--rep-penalty',
      String(opts.repPenalty),
      '--seed',
      String(opts.seed),
      '--threads',
      '2'
    );
    if (opts.greedy) args.push('--greedy');
    if (!opts.useInt8) args.push('--fp32');

    try {
      const timeoutMs = promptText.length > 1000000 ? 180000 : 60000;
      return await runKcJson<{
        prompt: string;
        generated_text: string;
        prompt_token_count: number;
        prompt_char_count: number;
        generated_token_count: number;
        elapsed_ms: number;
        tokens_per_sec: number;
        ms_per_token: number;
        peak_rss_mb: number;
      }>(args, timeoutMs);
    } finally {
      if (tmpPromptFile) {
        fs.rmSync(tmpPromptFile, { force: true });
      }
    }
  }

  app.post('/api/generate', async (req, res) => {
    try {
      const prompt = typeof req.body?.prompt === 'string' ? req.body.prompt : 'function binarySearch';
      const maxTokens = clampInt(req.body?.maxTokens, 1, 256, 32);
      const temp = clampFloat(req.body?.temperature, 0.05, 2.0, 0.8);
      const topK = clampInt(req.body?.topK, 1, 512, 20);
      const topP = clampFloat(req.body?.topP, 0.1, 1.0, 0.9);
      const repPenalty = clampFloat(req.body?.repetitionPenalty, 1.0, 2.0, 1.15);
      const greedy = Boolean(req.body?.greedy);
      const useInt8 = req.body?.useInt8 !== false;
      const seed = clampInt(req.body?.seed, 1, 2147483647, 1234);
      const reqCkpt = typeof req.body?.checkpoint === 'string' ? req.body.checkpoint : '';
      const ckptRel = CKPT_PATTERN.test(reqCkpt) ? reqCkpt : 'models/small_run/latest.kc';

      if (!fs.existsSync(path.join(KC_DIR, ckptRel))) {
        res.status(400).json({ error: 'No trained checkpoint found. Run a training session first.' });
        return;
      }

      const result = await runGenerateWithPrompt(prompt, {
        ckptRel,
        maxTokens,
        temp,
        topK,
        topP,
        repPenalty,
        greedy,
        useInt8,
        seed,
      });
      res.json(result);
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  // Stream up to >50M+ character plain-text contexts directly to disk -> C++ O(1)-RAM --prompt-file
  app.post('/api/context/generate', async (req, res) => {
    const tmpPromptFile = path.join(
      '/tmp',
      `kc_stream_${Date.now()}_${Math.random().toString(36).slice(2)}.txt`
    );
    try {
      const reqCkpt = typeof req.query?.checkpoint === 'string' ? req.query.checkpoint : '';
      const ckptRel = CKPT_PATTERN.test(reqCkpt) ? reqCkpt : 'models/experimental_swe_en/latest.kc';
      const fallback = fs.existsSync(path.join(KC_DIR, ckptRel))
        ? ckptRel
        : 'models/small_run/latest.kc';
      if (!fs.existsSync(path.join(KC_DIR, fallback))) {
        res.status(400).json({ error: 'No trained checkpoint found.' });
        return;
      }

      await new Promise<void>((resolve, reject) => {
        const ws = fs.createWriteStream(tmpPromptFile, { encoding: 'utf8' });
        let totalBytes = 0;
        const maxBytes = 64 * 1024 * 1024; // >64MB (>60M ASCII chars)
        req.on('data', (chunk: Buffer) => {
          totalBytes += chunk.length;
          if (totalBytes > maxBytes) {
            ws.destroy();
            req.destroy();
            reject(new Error('Context stream exceeded 64MB limit'));
            return;
          }
          ws.write(chunk);
        });
        req.on('end', () => ws.end(() => resolve()));
        req.on('error', reject);
        ws.on('error', reject);
      });

      const maxTokens = clampInt(req.query?.maxTokens, 1, 256, 32);
      const temp = clampFloat(req.query?.temperature, 0.05, 2.0, 0.45);
      const topK = clampInt(req.query?.topK, 1, 512, 10);
      const greedy = req.query?.greedy === 'true';
      const useInt8 = req.query?.useInt8 !== 'false';

      const args = [
        'generate',
        '--checkpoint',
        fallback,
        '--tokenizer',
        'data/processed/vocab.kctok',
        '--prompt-file',
        tmpPromptFile,
        '--max-tokens',
        String(maxTokens),
        '--temp',
        String(temp),
        '--top-k',
        String(topK),
        '--threads',
        '2',
      ];
      if (greedy) args.push('--greedy');
      if (!useInt8) args.push('--fp32');

      const result = await runKcJson(args, 300000);
      res.json(result);
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    } finally {
      fs.rmSync(tmpPromptFile, { force: true });
    }
  });

  app.post('/api/chat', async (req, res) => {
    try {
      const rawMessages = Array.isArray(req.body?.messages) ? req.body.messages : [];
      const sanitizedMessages: Array<{ role: 'user' | 'assistant'; content: string }> = [];
      for (const m of rawMessages.slice(-24)) {
        if (!m || typeof m.content !== 'string') continue;
        const content = m.content.trim();
        if (!content) continue;
        sanitizedMessages.push({
          role: m.role === 'assistant' ? 'assistant' : 'user',
          content,
        });
      }

      if (sanitizedMessages.length === 0) {
        res.status(400).json({ error: 'Please enter a non-empty message.' });
        return;
      }

      const reqCkpt = typeof req.body?.checkpoint === 'string' ? req.body.checkpoint : '';
      const validCkptPattern = /^models\/[a-zA-Z0-9_-]+\/(latest|best)\.kc$/;
      let ckptRel = validCkptPattern.test(reqCkpt) ? reqCkpt : 'models/small_run/latest.kc';

      if (!fs.existsSync(path.join(KC_DIR, ckptRel))) {
        const fallback = 'models/small_run/latest.kc';
        if (fs.existsSync(path.join(KC_DIR, fallback))) {
          ckptRel = fallback;
        } else {
          res.status(400).json({
            error: 'No trained checkpoint found. Run a training session in Train & Eval first.',
          });
          return;
        }
      }

      const promptMode = req.body?.promptMode === 'raw' ? 'raw' : 'dialogue';
      let formattedPrompt = '';
      if (promptMode === 'raw') {
        const lastUser = [...sanitizedMessages].reverse().find((m) => m.role === 'user');
        formattedPrompt = lastUser?.content ?? sanitizedMessages[sanitizedMessages.length - 1].content;
      } else {
        const lines: string[] = [];
        for (const msg of sanitizedMessages) {
          lines.push(`${msg.role === 'user' ? 'Question' : 'Answer'}: ${msg.content}`);
        }
        lines.push('Answer:');
        formattedPrompt = lines.join('\n');
      }

      const maxTokens = clampInt(req.body?.maxTokens, 4, 256, 48);
      const temp = clampFloat(req.body?.temperature, 0.05, 2.0, 0.55);
      const topK = clampInt(req.body?.topK, 1, 512, 12);
      const topP = clampFloat(req.body?.topP, 0.1, 1.0, 0.85);
      const repPenalty = clampFloat(req.body?.repetitionPenalty, 1.0, 2.0, 1.2);
      const greedy = Boolean(req.body?.greedy);
      const useInt8 = req.body?.useInt8 !== false;
      const seed = clampInt(req.body?.seed, 1, 2147483647, Math.floor(Math.random() * 1000000) + 1);

      const gen = await runGenerateWithPrompt(formattedPrompt, {
        ckptRel,
        maxTokens,
        temp,
        topK,
        topP,
        repPenalty,
        greedy,
        useInt8,
        seed,
      });

      const cleanRaw = (gen.generated_text ?? '').replace(/\uFFFD/g, '');
      let reply = cleanRaw;
      if (promptMode === 'dialogue') {
        const nextQuestionIdx = reply.indexOf('\nQuestion:');
        if (nextQuestionIdx > 0) {
          reply = reply.slice(0, nextQuestionIdx);
        }
        reply = reply.trim();
        if (!reply) {
          reply = cleanRaw.trim() || '(end of sequence)';
        }
      }

      res.json({
        reply,
        raw_generated_text: gen.generated_text ?? '',
        formatted_prompt:
          formattedPrompt.length > 1000
            ? `${formattedPrompt.slice(0, 500)}\n...[truncated ${formattedPrompt.length} chars]...`
            : formattedPrompt,
        checkpoint: ckptRel,
        precision: useInt8 ? 'int8' : 'fp32',
        prompt_token_count: gen.prompt_token_count,
        prompt_char_count: gen.prompt_char_count,
        generated_token_count: gen.generated_token_count,
        elapsed_ms: gen.elapsed_ms,
        tokens_per_sec: gen.tokens_per_sec,
        ms_per_token: gen.ms_per_token,
        peak_rss_mb: gen.peak_rss_mb,
      });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  function listCustomDatasetFiles() {
    const files: Array<{ domain: 'code' | 'english'; filename: string; bytes: number }> = [];
    for (const domain of ['code', 'english'] as const) {
      const dir = path.join(KC_DIR, 'data', 'raw', domain);
      if (!fs.existsSync(dir)) continue;
      for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        if (!entry.isFile() || !entry.name.startsWith('custom_')) continue;
        const st = fs.statSync(path.join(dir, entry.name));
        files.push({ domain, filename: entry.name, bytes: st.size });
      }
    }
    return files;
  }

  app.get('/api/dataset/custom', (_req, res) => {
    try {
      const dsStatsPath = path.join(KC_DIR, 'data', 'processed', 'dataset_stats.json');
      const stats = fs.existsSync(dsStatsPath)
        ? JSON.parse(fs.readFileSync(dsStatsPath, 'utf-8'))
        : null;
      res.json({ files: listCustomDatasetFiles(), stats });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.post('/api/dataset/add', async (req, res) => {
    try {
      const domain = req.body?.domain === 'english' ? 'english' : 'code';
      const rawTitle = typeof req.body?.title === 'string' ? req.body.title : 'sample';
      const slug =
        rawTitle
          .toLowerCase()
          .replace(/[^a-z0-9_-]+/g, '_')
          .replace(/^_+|_+$/g, '')
          .slice(0, 36) || 'sample';
      const content = typeof req.body?.content === 'string' ? req.body.content.trim() : '';
      if (content.length < 12) {
        res.status(400).json({ error: 'Please provide at least 12 characters of training text or code.' });
        return;
      }

      const ext = domain === 'code' ? '.ts' : '.txt';
      const filename = `custom_${slug}${ext}`;
      const targetPath = path.join(KC_DIR, 'data', 'raw', domain, filename);
      fs.writeFileSync(targetPath, `${content.slice(0, 5_000_000)}\n`, 'utf-8');

      let stats: unknown = null;
      if (req.body?.prepare !== false) {
        const prepareOut = await runKcJson([
          'dataset',
          'prepare',
          '--input',
          'data/raw',
          '--out',
          'data/processed',
          '--tokenizer',
          'data/processed/vocab.kctok',
          '--seq-len',
          '64',
        ]);
        const dsStatsPath = path.join(KC_DIR, 'data', 'processed', 'dataset_stats.json');
        stats = fs.existsSync(dsStatsPath)
          ? JSON.parse(fs.readFileSync(dsStatsPath, 'utf-8'))
          : prepareOut;
      }

      res.json({
        savedFile: `data/raw/${domain}/${filename}`,
        files: listCustomDatasetFiles(),
        stats,
      });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.post('/api/dataset/prepare', async (req, res) => {
    try {
      const seqLen = clampInt(req.body?.seqLen, 8, 512, 64);
      const prepareOut = await runKcJson([
        'dataset',
        'prepare',
        '--input',
        'data/raw',
        '--out',
        'data/processed',
        '--tokenizer',
        'data/processed/vocab.kctok',
        '--seq-len',
        String(seqLen),
      ]);
      const dsStatsPath = path.join(KC_DIR, 'data', 'processed', 'dataset_stats.json');
      const stats = fs.existsSync(dsStatsPath)
        ? JSON.parse(fs.readFileSync(dsStatsPath, 'utf-8'))
        : prepareOut;
      res.json(stats);
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.post('/api/tokenizer/encode', async (req, res) => {
    try {
      const text = typeof req.body?.text === 'string' ? req.body.text.slice(0, 2000) : '';
      const result = await runKcJson([
        'tokenizer',
        'encode',
        '--tokenizer',
        'data/processed/vocab.kctok',
        '--text',
        text,
      ]);
      res.json(result);
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.post('/api/tests', async (_req, res) => {
    try {
      const { stdout } = await execFileAsync('make', ['test'], {
        cwd: KC_DIR,
        timeout: 60000,
      });
      res.json({ passed: true, output: stdout });
    } catch (err) {
      res.status(500).json({ passed: false, error: (err as Error).message });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(3000, '0.0.0.0', () => {
    console.log('KenyaCode Research Workbench listening on http://0.0.0.0:3000');
  });
}

startServer();
