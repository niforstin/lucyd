-- Give every fact an embedding of its own text.
--
-- Facts are entity-attribute-value rows whose attribute is free text, so one
-- fact is written under many names over time (a consulting price lived on as
-- price, price_range, price_range_eur and consulting_service_price). A write
-- only ever superseded a row with the same (entity, attribute), and recall
-- found facts only through a literal entity name, so a changed fact left its
-- older wordings live and nothing could find them by meaning. The embedding
-- is what lets a write show the agent the live facts that say nearly the same
-- thing, and lets a search rank facts by the question.
--
-- NULL until embedded: memory_write embeds inline, and the hourly index run
-- embeds any live row still NULL (the backfill, or a write whose embedding
-- call failed). Dimensionless, like search.chunks.embedding, so the model is
-- kept beside it: rows embedded by another model are never compared, and the
-- index run re-embeds them.

ALTER TABLE knowledge.facts
    ADD COLUMN IF NOT EXISTS embedding vector,
    ADD COLUMN IF NOT EXISTS embedding_model text;
