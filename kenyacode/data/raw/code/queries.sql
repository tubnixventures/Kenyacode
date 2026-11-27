CREATE TABLE experiments (
    experiment_id INTEGER PRIMARY KEY,
    model_name TEXT NOT NULL,
    param_count INTEGER NOT NULL,
    val_loss REAL NOT NULL,
    created_at TEXT NOT NULL
);

SELECT model_name,
       param_count,
       ROUND(val_loss, 4) AS validation_loss
FROM experiments
WHERE val_loss < 4.5
ORDER BY val_loss ASC, param_count ASC
LIMIT 10;
