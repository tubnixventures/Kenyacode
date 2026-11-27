import express from 'express';

export function createTasksRouter(store) {
  const router = express.Router();

  router.get('/tasks', async (req, res, next) => {
    try {
      const limit = Math.min(100, Math.max(1, Number(req.query.limit) || 20));
      const status = typeof req.query.status === 'string' ? req.query.status : 'all';
      const items = await store.list({ limit, status });
      res.json({ items, count: items.length });
    } catch (error) {
      next(error);
    }
  });

  router.post('/tasks', async (req, res, next) => {
    try {
      const title = typeof req.body?.title === 'string' ? req.body.title.trim() : '';
      if (title.length < 3 || title.length > 140) {
        res.status(400).json({ error: 'Title must be between 3 and 140 characters.' });
        return;
      }
      const created = await store.create({ title, done: false });
      res.status(201).json(created);
    } catch (error) {
      next(error);
    }
  });

  router.patch('/tasks/:id', async (req, res, next) => {
    try {
      const id = req.params.id;
      const done = Boolean(req.body?.done);
      const updated = await store.update(id, { done });
      if (!updated) {
        res.status(404).json({ error: 'Task not found.' });
        return;
      }
      res.json(updated);
    } catch (error) {
      next(error);
    }
  });

  return router;
}

export function jsonErrorMiddleware(err, _req, res, _next) {
  const status = typeof err?.status === 'number' ? err.status : 500;
  const message = err instanceof Error ? err.message : 'Internal server error';
  res.status(status).json({ error: message });
}
