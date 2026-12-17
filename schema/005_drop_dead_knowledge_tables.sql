-- Drop two knowledge tables 001 created that no code ever read or wrote.
--
-- consolidation_file_hashes was the retired consolidation path's per-file
-- content-hash cache: the neutral extractor that filled it is gone (the agent
-- harvests its own facts), and nothing has queried it since.
-- evolution_state was a per-file "last evolved" watermark that never had a
-- writer at all.
--
-- Both are unreachable from the running framework, so their rows cannot be
-- reconstructed into anything and cannot be lost by anything.

DROP TABLE IF EXISTS knowledge.consolidation_file_hashes, knowledge.evolution_state;
