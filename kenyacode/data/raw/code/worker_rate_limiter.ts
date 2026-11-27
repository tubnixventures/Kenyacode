// Cloudflare Worker style edge request validator and token-bucket rate limiter

export interface RateLimitResult {
  allowed: boolean;
  remaining: number;
  resetAtMs: number;
}

export class MemoryRateLimiter {
  private readonly maxRequests: number;
  private readonly windowMs: number;
  private readonly buckets = new Map<string, { count: number; resetAtMs: number }>();

  constructor(maxRequests: number, windowMs: number) {
    this.maxRequests = maxRequests;
    this.windowMs = windowMs;
  }

  check(clientKey: string, nowMs = Date.now()): RateLimitResult {
    const existing = this.buckets.get(clientKey);
    if (!existing || nowMs >= existing.resetAtMs) {
      const next = { count: 1, resetAtMs: nowMs + this.windowMs };
      this.buckets.set(clientKey, next);
      return {
        allowed: true,
        remaining: Math.max(0, this.maxRequests - 1),
        resetAtMs: next.resetAtMs,
      };
    }

    if (existing.count >= this.maxRequests) {
      return {
        allowed: false,
        remaining: 0,
        resetAtMs: existing.resetAtMs,
      };
    }

    existing.count += 1;
    return {
      allowed: true,
      remaining: Math.max(0, this.maxRequests - existing.count),
      resetAtMs: existing.resetAtMs,
    };
  }
}

export function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json; charset=utf-8' },
  });
}
