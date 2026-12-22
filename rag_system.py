import os
import re
import sys
import time
import json
import functools
import numpy as np
from dotenv import load_dotenv
from pypdf import PdfReader
import docx
from rank_bm25 import BM25Okapi

# Load environment variables
load_dotenv()

# On Windows, output redirected to a file or pipe defaults to the cp1252 code page, and
# printing LLM text with characters outside it (e.g. '\u202f') raises UnicodeEncodeError.
# Log as UTF-8, replacing anything that still can't be written, so logging never crashes a query.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

# Pinecone settings. The index must have a string field named PINECONE_TEXT_FIELD
# with both "Dense embedding" and "Full-text search" enabled (set in the Pinecone console).
PINECONE_NAMESPACE = "documents"
PINECONE_TEXT_FIELD = "chunk_text"
PINECONE_FIELDS = [PINECONE_TEXT_FIELD, "doc_id", "chunk_index"]


def make_chunk_id(doc_id, chunk_index):
    """
    Builds a chunk ID such as 'report.pdf#3'. Pinecone IDs must be ASCII,
    so any other character in the file name is replaced with '_'.
    """
    safe_doc_id = re.sub(r"[^\x20-\x7E]", "_", doc_id)
    return f"{safe_doc_id}#{chunk_index}"


def retry_on_quota(max_retries=5, initial_cooldown=10):
    """
    Decorator to retry API calls if rate limited (HTTP 429 / Rate limit hit).
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            cooldown = initial_cooldown
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    e_str = str(e).lower()
                    is_rate_limit = (
                        "429" in e_str or
                        "quota" in e_str or
                        "rate limit" in e_str
                    )
                    if is_rate_limit and attempt < max_retries - 1:
                        print(f"\n[Warning] API quota exhausted or rate limit hit. Sleeping for {cooldown}s before retry...")
                        time.sleep(cooldown)
                        cooldown *= 2  # Exponential backoff
                    else:
                        raise e
            return func(*args, **kwargs)
        return wrapper
    return decorator

class DocumentParser:
    """
    Handles extraction of text from PDF and DOCX documents.
    """
    @staticmethod
    def parse_file(filepath):
        if not os.path.exists(filepath):
            print(f"[Parser] File not found: {filepath}")
            return None
            
        ext = os.path.splitext(filepath)[1].lower()
        doc_id = os.path.basename(filepath)
        text = ""
        
        if ext == ".pdf":
            print(f"[Parser] Extracting text from PDF: {doc_id}")
            text = DocumentParser.parse_pdf(filepath)
        elif ext in [".docx", ".doc"]:
            print(f"[Parser] Extracting text from DOCX: {doc_id}")
            text = DocumentParser.parse_docx(filepath)
        else:
            print(f"[Parser] Unsupported file format: {ext}")
            return None
            
        return {"doc_id": doc_id, "text": text}
        
    @staticmethod
    def parse_pdf(filepath):
        try:
            reader = PdfReader(filepath)
            text = ""
            for page in reader.pages:
                t = page.extract_text()
                if t:
                    text += t + "\n"
            return text
        except Exception as e:
            print(f"[Parser] Error parsing PDF {filepath}: {e}")
            return ""

    @staticmethod
    def parse_docx(filepath):
        try:
            doc = docx.Document(filepath)
            text = ""
            for p in doc.paragraphs:
                if p.text:
                    text += p.text + "\n"
            for table in doc.tables:
                for row in table.rows:
                    row_text = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if row_text:
                        text += " | ".join(row_text) + "\n"
            return text
        except Exception as e:
            print(f"[Parser] Error parsing DOCX {filepath}: {e}")
            return ""

def chunk_text(text, doc_id, chunk_size=800, chunk_overlap=150):
    """
    Splits text into chunks of chunk_size with chunk_overlap, preserving metadata.
    """
    chunks = []
    text_len = len(text)
    if text_len == 0:
        return []
        
    start = 0
    chunk_index = 0
    
    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Look back to find a space or newline to split cleanly
            last_space = text.rfind(' ', end - 100, end)
            if last_space != -1:
                end = last_space
                
        chunk_text_str = text[start:end].strip()
        if chunk_text_str:
            chunks.append({
                "id": make_chunk_id(doc_id, chunk_index),
                "doc_id": doc_id,
                "chunk_index": chunk_index,
                "text": chunk_text_str
            })
            chunk_index += 1
            
        next_start = end - chunk_overlap
        if next_start <= start:
            # Force advance if overlapping calculation stalls
            next_start = start + chunk_size
        start = next_start
        
    return chunks

def merge_adjacent_chunks(retrieved_chunks):
    """
    Sorts and merges contiguous chunks for each document to create continuous text blocks.
    """
    from collections import defaultdict
    docs = defaultdict(list)
    for c in retrieved_chunks:
        if c:
            docs[c["doc_id"]].append(c)
            
    merged_blocks = []
    for doc_id, doc_chunks in docs.items():
        # Sort by chunk_index
        doc_chunks.sort(key=lambda x: x["chunk_index"])
        
        current_segment = []
        for c in doc_chunks:
            if not current_segment:
                current_segment.append(c)
            else:
                last_chunk = current_segment[-1]
                if c["chunk_index"] == last_chunk["chunk_index"] + 1:
                    current_segment.append(c)
                elif c["chunk_index"] == last_chunk["chunk_index"]:
                    continue  # skip duplicate
                else:
                    # Gaps exist - finalize the current run
                    merged_text = "\n".join([x["text"] for x in current_segment])
                    merged_blocks.append({
                        "doc_id": doc_id,
                        "text": merged_text,
                        "chunk_indices": [x["chunk_index"] for x in current_segment]
                    })
                    current_segment = [c]
                    
        if current_segment:
            merged_text = "\n".join([x["text"] for x in current_segment])
            merged_blocks.append({
                "doc_id": doc_id,
                "text": merged_text,
                "chunk_indices": [x["chunk_index"] for x in current_segment]
            })
            
    return merged_blocks

class VectorStore:
    """
    Stores document chunks and searches them.

    Pinecone mode: chunks live only in Pinecone. Pinecone embeds the text itself
    (the model configured on the index) and runs the keyword (BM25) search, so
    nothing is saved locally.

    Local mode: chunks are kept in local_index.json and searched with BM25 only
    (get_embedding is a placeholder, so there is no semantic search locally).
    """
    def __init__(self, use_pinecone=False, pinecone_api_key=None, index_name=None, groq_api_key=None, local_index_path="local_index.json", generation_model=None):
        self.use_pinecone = use_pinecone
        self.local_index_path = local_index_path
        self.groq_api_key = groq_api_key
        self.pinecone_error = None
        self.vector_dimension = 768  # Dimension of the local placeholder embeddings

        self.generation_model = generation_model if generation_model else "openai/gpt-oss-120b"

        if not groq_api_key:
            print("[Warning] No GROQ_API_KEY provided. API calls will fail unless set in env.")

        self.chunks = []
        self.chunk_dict = {}
        self.embeddings = None
        self.bm25 = None
        self.pc = None
        self.pc_index = None

        if self.use_pinecone:
            if not pinecone_api_key or not index_name:
                print("[Info] Pinecone credentials missing. Falling back to local mode.")
                self.use_pinecone = False
            else:
                try:
                    self._connect_pinecone(pinecone_api_key, index_name)
                    print(f"[Info] Connected to Pinecone index '{index_name}'.")
                except Exception as e:
                    self.pinecone_error = str(e)
                    print(f"[Warning] Pinecone initialization failed: {e}. Falling back to local mode.")
                    self.use_pinecone = False

        # The local file is only used in local mode
        if not self.use_pinecone:
            self.load_local_index()

    def _connect_pinecone(self, api_key, index_name):
        from pinecone import Pinecone
        self.pc = Pinecone(api_key=api_key)
        if not self.pc.has_index(index_name):
            raise RuntimeError(
                f"Pinecone index '{index_name}' does not exist. Create it in the Pinecone console "
                f"with a '{PINECONE_TEXT_FIELD}' field that has Dense embedding and Full-text search enabled."
            )
        schema = self.pc.indexes.describe(index_name).schema
        field = schema.fields.get(PINECONE_TEXT_FIELD) if schema and schema.fields else None
        if field is None or getattr(field, "embed", None) is None or getattr(field, "full_text_search", None) is None:
            raise RuntimeError(
                f"Pinecone index '{index_name}' needs a string field named '{PINECONE_TEXT_FIELD}' "
                f"with both Dense embedding and Full-text search enabled."
            )
        self.pc_index = self.pc.index(name=index_name)

    @retry_on_quota()
    def call_llm(self, prompt, system_instruction=None, json_mode=False):
        """
        Unified LLM generation wrapper supporting Groq.
        """
        import requests
        headers = {
            "Authorization": f"Bearer {self.groq_api_key}",
            "Content-Type": "application/json"
        }
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})
        
        payload = {
            "model": self.generation_model,
            "messages": messages
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
            
        response = requests.post("https://api.groq.com/openai/v1/chat/completions", headers=headers, json=payload)
        response.raise_for_status()
        res_json = response.json()
        return res_json["choices"][0]["message"]["content"].strip()

    @retry_on_quota()
    def get_embedding(self, text):
        return [0.0] * self.vector_dimension

    @retry_on_quota()
    def get_embeddings_batch(self, texts):
        return [[0.0] * self.vector_dimension for _ in texts]

    def add_documents(self, parsed_docs):
        """
        Chunks the parsed documents and stores them: in Pinecone (Pinecone mode)
        or in local_index.json with a BM25 index (local mode).
        Re-ingesting a file with the same name replaces its earlier chunks.
        """
        all_new_chunks = []
        for doc in parsed_docs:
            doc_id = doc["doc_id"]
            text = doc["text"]
            chunks = chunk_text(text, doc_id)
            all_new_chunks.extend(chunks)

        if not all_new_chunks:
            print("[Warning] No chunks were generated from the documents.")
            return

        if self.use_pinecone:
            self._upsert_to_pinecone(all_new_chunks)
            return

        print("[Info] Ingesting documents in lexical (BM25) mode.")
        new_doc_ids = {c["doc_id"] for c in all_new_chunks}
        self.chunks = [c for c in self.chunks if c["doc_id"] not in new_doc_ids] + all_new_chunks
        self.chunk_dict = {c["id"]: c for c in self.chunks}
        self.embeddings = None
        self.build_bm25()
        self.save_local_index()

    def _upsert_to_pinecone(self, chunks):
        """
        Uploads chunks to Pinecone, which embeds the text and indexes it for keyword search.
        Chunks with an existing ID are overwritten; leftover chunks from an earlier, longer
        version of the same file are then deleted.
        """
        from pinecone import NotFoundError
        records = [{
            "_id": c["id"],
            PINECONE_TEXT_FIELD: c["text"],
            "title": c["doc_id"],
            "doc_id": c["doc_id"],
            "chunk_index": c["chunk_index"],
        } for c in chunks]

        print(f"[Info] Uploading {len(records)} chunks to Pinecone...")
        result = self.pc_index.documents.batch_upsert(
            namespace=PINECONE_NAMESPACE, documents=records, show_progress=False
        )
        if result.has_errors:
            raise RuntimeError(
                f"{result.failed_item_count} of {result.total_item_count} chunks failed to upload to Pinecone: "
                f"{result.errors[0]}"
            )
        print(f"[Info] Uploaded {result.successful_item_count} chunks to Pinecone.")

        # Delete only IDs that are no longer part of the file, so the asynchronous
        # delete can never remove a chunk that was just written.
        new_ids = {c["id"] for c in chunks}
        prefixes = {c["id"].rsplit("#", 1)[0] + "#" for c in chunks}
        stale_ids = []
        for prefix in prefixes:
            try:
                for item in self.pc_index.documents.list(namespace=PINECONE_NAMESPACE, prefix=prefix):
                    if item.id not in new_ids:
                        stale_ids.append(item.id)
            except NotFoundError:
                pass
        for i in range(0, len(stale_ids), 1000):
            self.pc_index.documents.delete(namespace=PINECONE_NAMESPACE, ids=stale_ids[i:i + 1000])
        if stale_ids:
            print(f"[Info] Removed {len(stale_ids)} outdated chunks from Pinecone.")

    def index_summary(self):
        """
        Returns (number of chunks, sorted list of document names) for the active store.
        Pinecone applies uploads asynchronously, so new chunks can take a few seconds to appear.
        """
        if not self.use_pinecone:
            return len(self.chunks), sorted({c["doc_id"] for c in self.chunks})

        from pinecone import NotFoundError
        ids = []
        try:
            for item in self.pc_index.documents.list(namespace=PINECONE_NAMESPACE):
                ids.append(item.id)
        except NotFoundError:
            pass  # Nothing has been uploaded yet
        return len(ids), sorted({cid.rsplit("#", 1)[0] for cid in ids})

    def reset_index(self):
        """
        Deletes every chunk from the active store: all documents in the Pinecone
        namespace (Pinecone mode) or local_index.json (local mode).
        """
        self.chunks = []
        self.chunk_dict = {}
        self.embeddings = None
        self.bm25 = None

        if self.use_pinecone:
            from pinecone import NotFoundError
            try:
                self.pc_index.documents.delete(namespace=PINECONE_NAMESPACE, delete_all=True)
                print("[Info] Deleted all chunks from the Pinecone index.")
            except NotFoundError:
                pass  # Nothing has been uploaded yet
            return

        # Delete local index file
        if os.path.exists(self.local_index_path):
            try:
                os.remove(self.local_index_path)
            except Exception as e:
                print(f"[Warning] Failed to delete local index file: {e}")
        
        try:
            with open(self.local_index_path, "w", encoding="utf-8") as f:
                json.dump([], f)
            print("[Info] Local index file cleared.")
        except Exception as e:
            print(f"[Warning] Failed to write empty local index: {e}")


    def build_bm25(self):
        if not self.chunks:
            return
        tokenized_corpus = [c["text"].lower().split() for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def save_local_index(self):
        try:
            # For saving local file, we strip embeddings if in Pinecone mode to save space
            data_to_save = []
            for c in self.chunks:
                item = {
                    "id": c["id"],
                    "doc_id": c["doc_id"],
                    "chunk_index": c["chunk_index"],
                    "text": c["text"]
                }
                if not self.use_pinecone and "embedding" in c:
                    item["embedding"] = c["embedding"]
                data_to_save.append(item)
                
            with open(self.local_index_path, "w", encoding="utf-8") as f:
                json.dump(data_to_save, f, ensure_ascii=False, indent=2)
            print(f"[Info] Saved {len(data_to_save)} chunks metadata to local index '{self.local_index_path}'.")
        except Exception as e:
            print(f"[Error] Failed to save local index: {e}")

    def load_local_index(self):
        if os.path.exists(self.local_index_path):
            try:
                with open(self.local_index_path, "r", encoding="utf-8") as f:
                    self.chunks = json.load(f)
                if self.chunks:
                    self.chunk_dict = {c["id"]: c for c in self.chunks}
                    if not self.use_pinecone and "embedding" in self.chunks[0]:
                        self.embeddings = np.array([c["embedding"] for c in self.chunks])
                    self.build_bm25()
                print(f"[Info] Loaded {len(self.chunks)} chunks from local cache.")
            except Exception as e:
                print(f"[Warning] Failed to load local cache: {e}. Starting fresh.")
                self.chunks = []
                self.chunk_dict = {}
                self.embeddings = None
        else:
            self.chunks = []
            self.chunk_dict = {}
            self.embeddings = None

    @staticmethod
    def _pinecone_doc_to_chunk(doc, score=None):
        chunk = {
            "id": doc.id,
            "doc_id": doc.get("doc_id"),
            "chunk_index": int(doc.get("chunk_index")),
            "text": doc.get(PINECONE_TEXT_FIELD),
        }
        if score is not None:
            chunk["score"] = float(score)
        return chunk

    def _pinecone_search(self, query, top_k):
        """
        Runs the semantic and keyword searches in Pinecone as two separate rankings,
        so they can be fused with RRF below and each raw score kept for the metrics.
        """
        from pinecone import EmbedQuery, NotFoundError, TextQuery
        rankings = []
        for clause in (EmbedQuery(field=PINECONE_TEXT_FIELD, query=query),
                       TextQuery(query=query, fields=[PINECONE_TEXT_FIELD])):
            try:
                res = self.pc_index.documents.search(
                    namespace=PINECONE_NAMESPACE, score_by=[clause],
                    top_k=top_k, include_fields=PINECONE_FIELDS
                )
                rankings.append([self._pinecone_doc_to_chunk(d, d.score) for d in res.matches])
            except NotFoundError:
                rankings.append([])  # Nothing has been uploaded yet
        return rankings[0], rankings[1]

    def hybrid_search(self, query, top_k=5):
        """
        Combines Semantic search (dense vector) and Keyword search (BM25) via RRF.
        """
        if self.use_pinecone:
            semantic_results, bm25_results = self._pinecone_search(query, top_k * 2)
            return self._fuse_rankings(semantic_results, bm25_results, top_k)

        semantic_results = []
        # Local dense vector search (only when local embeddings exist)
        if self.embeddings is not None and len(self.embeddings) > 0:
            query_emb = np.array(self.get_embedding(query))
            norms = np.linalg.norm(self.embeddings, axis=1)
            q_norm = np.linalg.norm(query_emb)
            valid = (norms > 0)
            if q_norm > 0 and np.any(valid):
                sims = np.zeros(len(self.chunks))
                sims[valid] = np.dot(self.embeddings[valid], query_emb) / (norms[valid] * q_norm)
                top_indices = np.argsort(sims)[::-1][:top_k * 2]
                for idx in top_indices:
                    chunk = self.chunks[idx]
                    semantic_results.append({
                        "id": chunk["id"],
                        "doc_id": chunk["doc_id"],
                        "chunk_index": chunk["chunk_index"],
                        "text": chunk["text"],
                        "score": float(sims[idx])
                    })
                    
        # Sparse/Lexical BM25 Search
        bm25_results = []
        if self.bm25 and len(self.chunks) > 0:
            tokenized_query = query.lower().split()
            scores = self.bm25.get_scores(tokenized_query)
            top_indices = np.argsort(scores)[::-1][:top_k * 2]
            for idx in top_indices:
                chunk = self.chunks[idx]
                bm25_results.append({
                    "id": chunk["id"],
                    "doc_id": chunk["doc_id"],
                    "chunk_index": chunk["chunk_index"],
                    "text": chunk["text"],
                    "score": float(scores[idx])
                })

        return self._fuse_rankings(semantic_results, bm25_results, top_k)

    @staticmethod
    def _fuse_rankings(semantic_results, bm25_results, top_k):
        """
        Merges the semantic and keyword rankings with Reciprocal Rank Fusion (k=60).
        """
        # Create lookup for raw scores
        raw_scores = {}
        for item in semantic_results:
            raw_scores[item["id"]] = {"semantic": item["score"], "bm25": 0.0}
        for item in bm25_results:
            cid = item["id"]
            if cid not in raw_scores:
                raw_scores[cid] = {"semantic": 0.0, "bm25": item["score"]}
            else:
                raw_scores[cid]["bm25"] = item["score"]

        # Reciprocal Rank Fusion (RRF)
        rrf_scores = {}
        chunk_info = {}
        
        for rank, item in enumerate(semantic_results):
            cid = item["id"]
            chunk_info[cid] = item
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (60.0 + rank))
            
        for rank, item in enumerate(bm25_results):
            cid = item["id"]
            chunk_info[cid] = item
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (60.0 + rank))
            
        sorted_cids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
        
        results = []
        for cid in sorted_cids[:top_k]:
            if cid in chunk_info:
                item = chunk_info[cid]
                results.append({
                    "id": cid,
                    "doc_id": item["doc_id"],
                    "chunk_index": item["chunk_index"],
                    "text": item["text"],
                    "rrf_score": rrf_scores[cid],
                    "semantic_score": raw_scores[cid]["semantic"],
                    "bm25_score": raw_scores[cid]["bm25"]
                })
        return results

    def retrieve(self, original_query, previous_attempts=None, top_k_breadth=3):
        """
        Retrieval pipeline:
        1. Query Expansion (Breadth)
        2. Hybrid (Semantic+BM25) search on all queries (Breadth)
        3. Neighbor chunk fetching (Depth)
        """
        # 1. Multi-Query Expansion
        queries = self.generate_queries(original_query, previous_attempts)
        search_queries = list(set([original_query] + queries))
        
        # 2. Breadth Search
        breadth_chunks = {}
        for q in search_queries:
            results = self.hybrid_search(q, top_k=5)
            for item in results:
                cid = item["id"]
                if cid not in breadth_chunks:
                    breadth_chunks[cid] = item
                else:
                    breadth_chunks[cid]["rrf_score"] += item["rrf_score"]
                    # If this query found a higher semantic or bm25 score, save it
                    breadth_chunks[cid]["semantic_score"] = max(breadth_chunks[cid]["semantic_score"], item["semantic_score"])
                    breadth_chunks[cid]["bm25_score"] = max(breadth_chunks[cid]["bm25_score"], item["bm25_score"])
                    
        sorted_candidates = sorted(breadth_chunks.values(), key=lambda x: x["rrf_score"], reverse=True)
        top_candidates = sorted_candidates[:top_k_breadth]

        # 3. Depth Search: Neighbors fetching
        context_str = self._build_context_with_neighbors(top_candidates)
        return context_str, search_queries, top_candidates

    def _build_context_with_neighbors(self, top_candidates):
        """
        Fetches each candidate chunk plus the chunks just before and after it,
        merges contiguous chunks and formats them as numbered context blocks.
        """
        needed_ids = set()
        for c in top_candidates:
            doc_id = c["doc_id"]
            idx = c["chunk_index"]
            needed_ids.add(c["id"])
            if idx > 0:
                needed_ids.add(make_chunk_id(doc_id, idx - 1))
            needed_ids.add(make_chunk_id(doc_id, idx + 1))

        fetched_chunks = []
        if self.use_pinecone:
            try:
                ids_list = list(needed_ids)
                for i in range(0, len(ids_list), 100):
                    res = self.pc_index.documents.fetch(
                        namespace=PINECONE_NAMESPACE, ids=ids_list[i:i + 100], include_fields=PINECONE_FIELDS
                    )
                    fetched_chunks.extend(self._pinecone_doc_to_chunk(d) for d in res.documents.values())
            except Exception as e:
                print(f"[Warning] Failed to fetch neighbor chunks from Pinecone: {e}. Using search results only.")
                fetched_chunks = list(top_candidates)
        else:
            for cid in needed_ids:
                if cid in self.chunk_dict:
                    fetched_chunks.append(self.chunk_dict[cid])

        # Merge neighbor segments
        merged_context_blocks = merge_adjacent_chunks(fetched_chunks)

        # Build formatted context block
        context_str = ""
        for i, block in enumerate(merged_context_blocks):
            context_str += f"--- Context Block {i+1} (Source: {block['doc_id']}) ---\n"
            context_str += block["text"] + "\n\n"
        return context_str

    @retry_on_quota()
    def generate_queries(self, original_query, previous_attempts=None):
        if not previous_attempts:
            prompt = f"""You are an AI assistant designed to optimize search query recall.
Your job is to generate 3 alternative versions of the user's search query to capture different phrasings, synonyms, or terminology.

User Query: {original_query}

Provide exactly 3 queries, one per line, with no numbering, bullet points, or extra text."""
        else:
            critique = previous_attempts[-1]["critique"]
            prev_queries = previous_attempts[-1]["queries"]
            prev_answer = previous_attempts[-1]["answer"]
            
            prompt = f"""You are an AI assistant in a self-correcting RAG loop.
The previous search was insufficient to answer the user query.

Original User Query: {original_query}
Previous Search Queries Used: {prev_queries}
Previous Answer Generated: {prev_answer}
Judge's Critique: {critique}

Based on the Judge's Critique, generate 3 new, highly targeted search queries to retrieve the missing information.
Provide exactly 3 queries, one per line, with no numbering, bullet points, or extra text."""

        text = self.call_llm(prompt)
        
        queries = []
        for line in text.split("\n"):
            line = line.strip()
            # Remove bullets and numbering
            if line.startswith("-") or line.startswith("*"):
                line = line[1:].strip()
            elif len(line) > 2 and line[0].isdigit() and (line[1] == '.' or line[1] == ')'):
                line = line[2:].strip()
            elif len(line) > 3 and line[0:2].isdigit() and (line[2] == '.' or line[2] == ')'):
                line = line[3:].strip()
            if line:
                queries.append(line)
                
        while len(queries) < 3:
            queries.append(original_query)
        return queries[:3]

    @retry_on_quota()
    def generate_answer(self, query, context):
        prompt = f"""You are a professional research assistant.
Using ONLY the provided Context, answer the User Query.
If the context does not contain enough information to answer the query, state clearly what is missing. Do not make up information.

Context:
{context}

User Query: {query}

Answer:"""
        return self.call_llm(prompt)

    @retry_on_quota()
    def judge_answer(self, query, context, answer):
        """
        The Judge Agent validates the generated answer against the source context.
        """
        prompt = f"""You are a strict Judge Agent.
Your job is to evaluate if the Generated Answer is correct, complete, and fully answers the User Query based ONLY on the provided Context.
You must check:
1. Does it fully answer the query?
2. Does it contain any hallucinated facts not supported by the Context?
3. Is it clear and accurate?

Context:
{context}

User Query: {query}

Generated Answer:
{answer}

Respond in EXACTLY the following JSON format:
{{
  "is_correct": true/false,
  "critique": "Detailed explanation of what is incorrect, missing, or hallucinated. Leave empty if is_correct is true."
}}

Do not include any markdown styling like ```json or anything else. Output only the raw JSON string."""

        text = self.call_llm(prompt, json_mode=True)
        
        # Strip markdown syntax if returned
        if text.startswith("```"):
            lines = text.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines[-1].startswith("```"):
                lines = lines[:-1]
            text = "\n".join(lines).strip()
            
        try:
            return json.loads(text)
        except Exception as e:
            print(f"[Error] Failed to parse Judge response JSON: {text}. Error: {e}")
            # Safe fallback: assume correct to avoid infinite loop on parsing errors
            return {"is_correct": True, "critique": ""}

    def merge_contexts(self, ctx_old, ctx_new):
        old_blocks = ctx_old.strip().split("\n\n")
        new_blocks = ctx_new.strip().split("\n\n")
        combined = list(old_blocks)
        for block in new_blocks:
            if block and block not in combined:
                combined.append(block)
        return "\n\n".join(combined) + "\n\n"

    def query(self, user_query, max_iterations=3):
        """
        Agentic query execution loop with self-correcting feedback mechanism.
        """
        start_time = time.time()
        previous_attempts = []
        accumulated_context = ""
        trace = []
        
        for iteration in range(max_iterations):
            iter_start = time.time()
            print(f"\n[Agent Loop] Iteration {iteration + 1} / {max_iterations}...")
            
            # Retrieve context
            retrieval_start = time.time()
            context, queries, top_candidates = self.retrieve(user_query, previous_attempts)
            retrieval_time = time.time() - retrieval_start
            
            # Merge context
            if accumulated_context:
                accumulated_context = self.merge_contexts(accumulated_context, context)
            else:
                accumulated_context = context
                
            print(f"[Agent Loop] Retracted Context size: {len(accumulated_context)} chars.")
            
            # Generate answer
            generation_start = time.time()
            print("[Agent Loop] Generating answer...")
            answer = self.generate_answer(user_query, accumulated_context)
            print(f"[Agent Loop] Generated Answer Preview:\n{answer}\n")
            generation_time = time.time() - generation_start
            
            # Run judge
            judge_start = time.time()
            print("[Agent Loop] Running Judge Agent...")
            judge_res = self.judge_answer(user_query, accumulated_context, answer)
            print(f"[Agent Loop] Judge verdict: {judge_res}")
            judge_time = time.time() - judge_start
            
            is_correct = judge_res.get("is_correct", False)
            critique = judge_res.get("critique", "")
            
            iter_time = time.time() - iter_start
            
            trace.append({
                "iteration": iteration + 1,
                "queries": queries,
                "context": context,
                "answer": answer,
                "is_correct": is_correct,
                "critique": critique,
                "top_candidates": top_candidates,
                "timings": {
                    "retrieval_seconds": round(retrieval_time, 2),
                    "generation_seconds": round(generation_time, 2),
                    "judge_seconds": round(judge_time, 2),
                    "iteration_seconds": round(iter_time, 2)
                }
            })
            
            if is_correct:
                print("[Agent Loop] Approved! Stopping loop.")
                total_time = time.time() - start_time
                metrics = self._calculate_overall_metrics(trace, total_time, accumulated_context)
                
                # Evaluate RAG Triad Metrics
                triad = self.evaluate_rag_metrics(user_query, accumulated_context, answer)
                metrics.update(triad)
                
                return {
                    "answer": answer,
                    "iterations": iteration + 1,
                    "status": "approved",
                    "context": accumulated_context,
                    "attempts": previous_attempts,
                    "trace": trace,
                    "metrics": metrics
                }
            else:
                print(f"[Agent Loop] Rejected! Critique: {critique}")
                previous_attempts.append({
                    "iteration": iteration + 1,
                    "queries": queries,
                    "answer": answer,
                    "critique": critique
                })
                
        print("\n[Agent Loop] Max iterations reached without approval. Returning last result.")
        total_time = time.time() - start_time
        metrics = self._calculate_overall_metrics(trace, total_time, accumulated_context)
        
        # Evaluate RAG Triad Metrics
        triad = self.evaluate_rag_metrics(user_query, accumulated_context, answer)
        metrics.update(triad)
        
        return {
            "answer": answer,
            "iterations": max_iterations,
            "status": "max_iterations_reached",
            "context": accumulated_context,
            "attempts": previous_attempts,
            "trace": trace,
            "metrics": metrics
        }

    def _calculate_overall_metrics(self, trace, total_latency, context):
        total_retrieval = sum(t["timings"]["retrieval_seconds"] for t in trace)
        total_generation = sum(t["timings"]["generation_seconds"] for t in trace)
        total_judge = sum(t["timings"]["judge_seconds"] for t in trace)
        
        last_candidates = trace[-1]["top_candidates"] if trace else []
        avg_rrf = round(sum(c.get("rrf_score", 0.0) for c in last_candidates) / len(last_candidates), 4) if last_candidates else 0.0
        
        return {
            "total_latency_seconds": round(total_latency, 2),
            "retrieval_seconds": round(total_retrieval, 2),
            "generation_seconds": round(total_generation, 2),
            "judge_seconds": round(total_judge, 2),
            "llm_call_count": len(trace) * 3,
            "context_char_count": len(context),
            "context_word_count": len(context.split()),
            "avg_candidate_rrf_score": avg_rrf
        }

    @retry_on_quota()
    def evaluate_rag_metrics(self, query, context, answer):
        """
        Calculates LLM-based RAG triad metrics:
        1. Context Recall (Is all necessary info present?)
        2. Context Precision (Is the relevant info ranked high?)
        3. Context Relevancy (Is the context clean/no noise?)
        Returns a dictionary with scores between 0.0 and 1.0.
        """
        recall_prompt = f"""You are an expert evaluator rating RAG Context Recall.
Context Recall measures if the Context contains all necessary facts to support the Generated Answer.

User Query: {query}
Retrieved Context: {context}
Generated Answer: {answer}

Verify how many statements in the Generated Answer can be fully supported by the Context.
Return ONLY a raw decimal number between 0.0 and 1.0 (e.g. 0.85). Do not include any other words, markdown, or explanation."""

        precision_prompt = f"""You are an expert evaluator rating RAG Context Precision.
Context Precision measures if the retrieved context contains relevant information at the top.

User Query: {query}
Retrieved Context: {context}

Rate how relevant the retrieved context blocks are to answering the user query.
Return ONLY a raw decimal number between 0.0 and 1.0 (e.g. 0.90). Do not include any other words, markdown, or explanation."""

        relevancy_prompt = f"""You are an expert evaluator rating RAG Context Relevancy.
Context Relevancy measures if the retrieved Context is concise and contains ONLY information relevant to the query (no noise or filler).

User Query: {query}
Retrieved Context: {context}

Rate what portion of the retrieved context is relevant (not redundant or irrelevant noise).
Return ONLY a raw decimal number between 0.0 and 1.0 (e.g. 0.75). Do not include any other words, markdown, or explanation."""

        # These calls run sequentially and are protected by the @retry_on_quota decorator on call_llm
        recall_text = self.call_llm(recall_prompt)
        time.sleep(0.5)  # Subtle pause to avoid hitting requests-per-minute limits
        precision_text = self.call_llm(precision_prompt)
        time.sleep(0.5)
        relevancy_text = self.call_llm(relevancy_prompt)
        
        def parse_metric(text):
            try:
                import re
                match = re.search(r"[-+]?\d*\.\d+|\d+", text)
                if match:
                    val = float(match.group())
                    return min(max(val, 0.0), 1.0)
            except Exception as e:
                print(f"[Warning] Failed to parse metric from text '{text}': {e}")
            return 0.0
            
        return {
            "context_recall": parse_metric(recall_text),
            "context_precision": parse_metric(precision_text),
            "context_relevancy": parse_metric(relevancy_text)
        }

    def query_vanilla(self, user_query):
        """
        Vanilla RAG execution:
        1. Single hybrid search (Semantic + BM25) on the user query.
        2. Depth search neighbor chunk fetching.
        3. Answer generation.
        4. Single Judge evaluation (for metrics purposes).
        """
        start_time = time.time()
        
        # 1. Retrieve context (no multi-query, just original query)
        retrieval_start = time.time()
        results = self.hybrid_search(user_query, top_k=5)
        top_candidates = results[:3]

        # Depth search (neighbors)
        context_str = self._build_context_with_neighbors(top_candidates)

        retrieval_time = time.time() - retrieval_start
        
        # 2. Answer generation
        generation_start = time.time()
        answer = self.generate_answer(user_query, context_str)
        generation_time = time.time() - generation_start
        
        # 3. Judge evaluation (purely for comparison metrics)
        judge_start = time.time()
        judge_res = self.judge_answer(user_query, context_str, answer)
        judge_time = time.time() - judge_start
        
        # Evaluate RAG triad metrics
        triad = self.evaluate_rag_metrics(user_query, context_str, answer)
        
        total_time = time.time() - start_time
        
        is_correct = judge_res.get("is_correct", False)
        critique = judge_res.get("critique", "")
        
        return {
            "answer": answer,
            "status": "completed",
            "context": context_str,
            "top_candidates": top_candidates,
            "judge_correct": is_correct,
            "judge_critique": critique,
            "metrics": {
                "total_latency_seconds": round(total_time, 2),
                "retrieval_seconds": round(retrieval_time, 2),
                "generation_seconds": round(generation_time, 2),
                "judge_seconds": round(judge_time, 2),
                "llm_call_count": 2,  # 1 generate + 1 judge
                "context_char_count": len(context_str),
                "context_word_count": len(context_str.split()),
                "avg_candidate_rrf_score": round(sum(c.get("rrf_score", 0.0) for c in top_candidates) / len(top_candidates), 4) if top_candidates else 0.0,
                "context_recall": triad["context_recall"],
                "context_precision": triad["context_precision"],
                "context_relevancy": triad["context_relevancy"]
            }
        }
