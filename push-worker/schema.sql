CREATE TABLE IF NOT EXISTS subscriptions (
  endpoint TEXT PRIMARY KEY,
  p256dh TEXT NOT NULL,
  auth TEXT NOT NULL,
  site TEXT NOT NULL DEFAULT 'ANY',
  min_flyability INTEGER NOT NULL DEFAULT 65,
  min_wstar REAL NOT NULL DEFAULT 1.2,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sent_notifications (
  endpoint TEXT NOT NULL,
  forecast_date TEXT NOT NULL,
  sent_at TEXT NOT NULL,
  PRIMARY KEY (endpoint, forecast_date)
);
