-- Core SQL table design, constraints, and indexed queries

CREATE TABLE accounts (
  id INTEGER PRIMARY KEY,
  email TEXT NOT NULL UNIQUE,
  full_name TEXT NOT NULL,
  is_active INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL
);

CREATE TABLE sessions (
  id INTEGER PRIMARY KEY,
  account_id INTEGER NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
  token_hash TEXT NOT NULL UNIQUE,
  expires_at TEXT NOT NULL
);

CREATE INDEX idx_sessions_account ON sessions(account_id);

-- Select active accounts with session counts
SELECT a.id, a.email, a.full_name, COUNT(s.id) AS active_sessions
FROM accounts a
LEFT JOIN sessions s ON s.account_id = a.id
WHERE a.is_active = 1
GROUP BY a.id, a.email, a.full_name
ORDER BY a.id ASC
LIMIT 25;
