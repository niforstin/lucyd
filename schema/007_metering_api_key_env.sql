-- The pooled key that answered a call (lucyd providers.key_pool): the env var
-- name a provider file's api_key_env or pool_key_envs gives it, never a value.
-- NULL for a call outside a key pool and for every row before this migration.
ALTER TABLE metering.costs ADD COLUMN api_key_env TEXT;
