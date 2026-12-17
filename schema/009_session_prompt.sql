-- The system prompt a session sends on every call, rendered once from the
-- workspace files when the session opens or after a compaction, so a restart
-- sends the same bytes (lucyd pipeline, MessagePipeline._prompt_changes), and
-- the render the session was last told about: a file changed since goes out
-- once, as the next turn's turn_changes. Both [{"text", "tier"}] lists; NULL
-- before the first turn, after a compaction and once the session is closed.
ALTER TABLE sessions.sessions ADD COLUMN prompt_sent JSONB;
ALTER TABLE sessions.sessions ADD COLUMN prompt_seen JSONB;
