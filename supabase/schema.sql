-- ==============================================================================
-- Supabase Postgres + pgvector Schema for Loan Policy RAG Assistant
-- Target Embedding Model: nomic-embed-text (768 dimensions)
-- Similarity Metric: Cosine Similarity (vector_cosine_ops, <=> operator)
-- ==============================================================================

-- 1. Enable the pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Drop existing table if recreating
DROP TABLE IF EXISTS public.loan_policy_chunks CASCADE;

-- 3. Create the chunks storage table
CREATE TABLE public.loan_policy_chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    chunk_id INT NOT NULL,
    doc_name TEXT NOT NULL,
    page_number INT NOT NULL,
    chunk_index INT NOT NULL,
    section TEXT NOT NULL,
    chunk_text TEXT NOT NULL,
    char_length INT NOT NULL,
    word_count INT NOT NULL,
    embedding VECTOR(768) NOT NULL,
    metadata JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ DEFAULT timezone('utc'::text, now()) NOT NULL
);

-- 4. Enable Row Level Security (RLS)
ALTER TABLE public.loan_policy_chunks ENABLE ROW LEVEL SECURITY;

-- Allow public read access for retrieval
CREATE POLICY "Allow public read access"
ON public.loan_policy_chunks
FOR SELECT
TO public
USING (true);

-- Allow authenticated or service role write access
CREATE POLICY "Allow service role insert and update"
ON public.loan_policy_chunks
FOR ALL
TO authenticated, service_role
USING (true)
WITH CHECK (true);

-- 5. Create HNSW Index for rapid approximate nearest neighbor (ANN) cosine search
-- Cosine distance operator (<=>) is optimal for text chunks with variable token lengths
CREATE INDEX IF NOT EXISTS loan_policy_chunks_embedding_hnsw_idx 
ON public.loan_policy_chunks 
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

-- Auxiliary B-Tree indexes for metadata filtering
CREATE INDEX IF NOT EXISTS loan_policy_chunks_doc_name_idx ON public.loan_policy_chunks(doc_name);
CREATE INDEX IF NOT EXISTS loan_policy_chunks_page_idx ON public.loan_policy_chunks(page_number);

-- 6. Stored Procedure (RPC) for Semantic Vector Search
CREATE OR REPLACE FUNCTION match_loan_chunks (
    query_embedding VECTOR(768),
    match_threshold FLOAT DEFAULT 0.20,
    match_count INT DEFAULT 10,
    filter_doc TEXT DEFAULT NULL
)
RETURNS TABLE (
    id UUID,
    chunk_id INT,
    doc_name TEXT,
    page_number INT,
    chunk_index INT,
    section TEXT,
    chunk_text TEXT,
    similarity FLOAT
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        lpc.id,
        lpc.chunk_id,
        lpc.doc_name,
        lpc.page_number,
        lpc.chunk_index,
        lpc.section,
        lpc.chunk_text,
        1 - (lpc.embedding <=> query_embedding) AS similarity
    FROM public.loan_policy_chunks lpc
    WHERE (filter_doc IS NULL OR lpc.doc_name = filter_doc)
      AND 1 - (lpc.embedding <=> query_embedding) >= match_threshold
    ORDER BY lpc.embedding <=> query_embedding ASC
    LIMIT match_count;
END;
$$;
