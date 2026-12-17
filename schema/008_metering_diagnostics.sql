-- What Anthropic's diagnostics said about a call (lucyd providers/anthropic.py):
-- cache_miss_reason the type of diagnostics.cache_miss_reason (beta
-- cache-diagnosis-2026-04-07; 'pending' while the API's comparison runs),
-- input_transformations how many changes the API made to the request (beta
-- thinking-binding-controls-2026-08-01: a thinking block dropped, …), and
-- refusal_category the stop_details.category of a call the model declined
-- (cyber, bio, reasoning_extraction, …). NULL when nothing was reported and for
-- every row before this migration.
ALTER TABLE metering.costs
    ADD COLUMN cache_miss_reason TEXT,
    ADD COLUMN input_transformations INTEGER,
    ADD COLUMN refusal_category TEXT;
