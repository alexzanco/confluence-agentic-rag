-- Enable required extensions
CREATE EXTENSION IF NOT EXISTS vector;

-- Tables
CREATE TABLE IF NOT EXISTS pages (
  page_id TEXT PRIMARY KEY,
  space TEXT NOT NULL,
  title TEXT NOT NULL,
  url TEXT NOT NULL,
  version INTEGER NOT NULL,
  last_modified TIMESTAMPTZ NOT NULL,
  labels JSONB,
  tags JSONB,
  topics JSONB,
  properties JSONB
);

-- Choose embedding dimension to match model (BGE-M3 = 1024)
CREATE TABLE IF NOT EXISTS sections (
  id UUID PRIMARY KEY,
  page_id TEXT NOT NULL REFERENCES pages(page_id) ON DELETE CASCADE,
  anchor TEXT NOT NULL,
  h_level INTEGER NOT NULL,
  title TEXT NOT NULL,
  html TEXT,
  text TEXT,
  tsv tsvector,
  embedding VECTOR(1024)
);

CREATE INDEX IF NOT EXISTS idx_sections_page_anchor ON sections(page_id, anchor);
CREATE INDEX IF NOT EXISTS idx_pages_last_modified ON pages(last_modified);

-- Full-text GIN index
CREATE INDEX IF NOT EXISTS idx_sections_tsv ON sections USING GIN (tsv);

-- Vector index (HNSW if available, falls back to ivfflat depending on pgvector version)
-- For pgvector >= 0.5.0, HNSW is available
DO $$
BEGIN
  BEGIN
    EXECUTE 'CREATE INDEX IF NOT EXISTS idx_sections_embedding_hnsw ON sections USING hnsw (embedding vector_l2_ops)';
  EXCEPTION WHEN OTHERS THEN
    -- fallback to ivfflat
    EXECUTE 'CREATE INDEX IF NOT EXISTS idx_sections_embedding_ivf ON sections USING ivfflat (embedding vector_l2_ops)';
  END;
END $$;

-- Trigger to maintain tsv
CREATE OR REPLACE FUNCTION sections_tsv_trigger() RETURNS trigger AS $$
BEGIN
  NEW.tsv := to_tsvector('simple', coalesce(NEW.title,'') || ' ' || coalesce(NEW.text,''));
  RETURN NEW;
END
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_sections_tsv ON sections;
CREATE TRIGGER trg_sections_tsv BEFORE INSERT OR UPDATE OF title, text ON sections
FOR EACH ROW EXECUTE FUNCTION sections_tsv_trigger();

-- Sync state for delta polling
CREATE TABLE IF NOT EXISTS sync_state (
  id BOOLEAN PRIMARY KEY DEFAULT TRUE,
  last_sync_at TIMESTAMPTZ
);

INSERT INTO sync_state(id, last_sync_at)
  VALUES(TRUE, NULL)
  ON CONFLICT (id) DO NOTHING;


