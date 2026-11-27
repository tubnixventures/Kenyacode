import type { Request, Response, NextFunction } from 'express';

export interface ApiError {
  status: number;
  message: string;
}

export function validatePositiveInt(raw: unknown, field: string): number {
  const value = Number(raw);
  if (!Number.isInteger(value) || value <= 0) {
    throw { status: 400, message: `${field} must be a positive integer` } satisfies ApiError;
  }
  return value;
}

export function asyncHandler(
  fn: (req: Request, res: Response, next: NextFunction) => Promise<void>
) {
  return (req: Request, res: Response, next: NextFunction): void => {
    fn(req, res, next).catch(next);
  };
}

export function errorMiddleware(
  err: unknown,
  _req: Request,
  res: Response,
  _next: NextFunction
): void {
  const apiErr = err as Partial<ApiError>;
  const status = typeof apiErr.status === 'number' ? apiErr.status : 500;
  const message =
    typeof apiErr.message === 'string' && status < 500
      ? apiErr.message
      : 'Internal server error';
  res.status(status).json({ error: message });
}
