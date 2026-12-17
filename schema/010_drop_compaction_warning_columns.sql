-- Drop the two sessions.sessions columns 001 created for the compaction
-- warning.
--
-- The warning is gone: no limit is shown to the model, so
-- no session carries a pending warning or remembers that it warned, and no
-- code has read or written either column since. They stayed until no rollback
-- image read them: the image before this one loads sessions without them.
-- Their values (a flag and an undelivered cue) have no reader to lose.

ALTER TABLE sessions.sessions
    DROP COLUMN IF EXISTS warned_about_compaction,
    DROP COLUMN IF EXISTS pending_system_warning;
