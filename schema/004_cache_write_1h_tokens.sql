-- Split cache writes by TTL for correct billing: Anthropic charges 1h-TTL
-- writes at 2x base, 5m writes at 1.25x. cache_write_tokens stays the total;
-- this column is the 1h subset. Rows before this migration were all billed
-- at the 5m rate and stay as recorded (0 here) — the split was not observable
-- per row, so no backfill.
ALTER TABLE metering.costs ADD COLUMN cache_write_1h_tokens INT NOT NULL DEFAULT 0;
