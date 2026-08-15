"""
╔══════════════════════════════════════════════════════════════════════╗
║         TRISHULA GRAPH RAG  —  TrishulaGraphRAG                     ║
║         Sovereign Wrapper: lightrag-hku                              ║
║         Doctrine: Law I Pulse Receipt | Qdrant Backend              ║
║         Dual-Level: Entity Graph + Thematic Relationship             ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# ── Storage paths ─────────────────────────────────────────────────────
GRAPH_STORE    = Path(r"D:\Trishula-Infra\qdrant_store\lightrag_graph")
LEDGER_PATH    = Path(r"D:\Trishula-Infra\Swarm-Core\Ledger\trishula_ledger.jsonl")
BACKUP_PATH    = Path(r"D:\Trishula-Infra\Swarm-Core\backups")

GRAPH_STORE.mkdir(parents=True, exist_ok=True)
LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
BACKUP_PATH.mkdir(parents=True, exist_ok=True)


def _write_ledger(action: str, summary: str, op_id: str) -> None:
    """Rule 1 — Immutable JSONL receipt."""
    entry = {
        "op_id": op_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "module": "TrishulaGraphRAG",
        "action": action,
        "summary": summary,
        "doctrine": "LawI:PulseReceipt|Rule1:Ledger"
    }
    with open(LEDGER_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


class TrishulaGraphRAG:
    """
    Sovereign dual-level knowledge graph RAG engine.

    Wraps LightRAG (HKUDS) — 10–100x cheaper than Microsoft GraphRAG:
    - LOW-LEVEL: Named entity extraction + relationship links
    - HIGH-LEVEL: Thematic community summaries for global queries
    - HYBRID: Combines both for maximum retrieval coverage

    Storage: D:\\Trishula-Infra\\qdrant_store\\lightrag_graph
    Embedder: FastEmbed BAAI/bge-small-en-v1.5 (local, no cloud)
    LLM:      Local Ollama (llama3.2:3b or qwen2.5:3b)

    Usage:
        rag = TrishulaGraphRAG()
        await rag.index_text("The 2024 NFL season showed...")
        result = await rag.query("What were the major offensive trends?")
    """

    def __init__(
        self,
        working_dir: Optional[str] = None,
        llm_model: str = "llama3.2:3b",
        embed_model: str = "BAAI/bge-small-en-v1.5",
    ):
        self.working_dir = Path(working_dir or GRAPH_STORE)
        self.llm_model = llm_model
        self.embed_model = embed_model
        self._rag = None
        print(f"[TrishulaGraphRAG] Graph store: {self.working_dir}")
        print(f"[TrishulaGraphRAG] LLM: {llm_model} | Embedder: {embed_model}")

    async def _init_rag(self):
        """Lazy-initialize LightRAG with local Ollama LLM and FastEmbed."""
        if self._rag is not None:
            return

        try:
            from lightrag import LightRAG, QueryParam
            from lightrag.llm.ollama import ollama_model_complete, ollama_embed
            from lightrag.utils import EmbeddingFunc
            import numpy as np

            async def local_llm(prompt, system_prompt=None, **kwargs):
                """Route LLM calls to local Ollama endpoint."""
                return await ollama_model_complete(
                    prompt,
                    system_prompt=system_prompt,
                    hashing_kv=None,
                    model=self.llm_model,
                    host="http://localhost:11434",
                    **kwargs
                )

            async def local_embed(texts):
                """Route embeddings to FastEmbed (no cloud)."""
                from fastembed import TextEmbedding
                embedder = TextEmbedding(model_name=self.embed_model)
                vectors = list(embedder.embed(texts))
                return [v.tolist() for v in vectors]

            self._rag = LightRAG(
                working_dir=str(self.working_dir),
                llm_model_func=local_llm,
                embedding_func=EmbeddingFunc(
                    embedding_dim=384,
                    max_token_size=512,
                    func=local_embed
                ),
            )
            self._QueryParam = QueryParam
            print("[TrishulaGraphRAG] ✅ LightRAG initialized with local Ollama + FastEmbed")

        except ImportError as e:
            print(f"[TrishulaGraphRAG] ❌ Import error: {e}")
            raise

    async def index_text(self, text: str, source_label: str = "direct") -> dict:
        """
        Index text into the dual-level knowledge graph.

        Args:
            text: Raw text to index (documents, picks history, news, etc.)
            source_label: Label for ledger receipt

        Returns:
            dict with op_id and status
        """
        await self._init_rag()
        op_id = str(uuid.uuid4())[:8]

        print(f"\n[TrishulaGraphRAG] Indexing {len(text)} chars | OP {op_id}")

        # Rule 0: Shadow snapshot
        snap = BACKUP_PATH / f"graphrag_{op_id}_shadow.json"
        snap.write_text(json.dumps({
            "op_id": op_id, "source": source_label,
            "preview": text[:300], "rule": "Rule0:ShadowMandate"
        }, indent=2))

        try:
            await self._rag.ainsert(text)
            _write_ledger("INDEX", f"Indexed {len(text)} chars from '{source_label}'", op_id)
            print(f"  ✅ Indexed successfully | OP {op_id}")
            return {"op_id": op_id, "status": "OK", "chars": len(text)}
        except Exception as e:
            _write_ledger("INDEX_ERROR", str(e), op_id)
            print(f"  ❌ Index error: {e}")
            return {"op_id": op_id, "status": "ERROR", "error": str(e)}

    async def query(
        self,
        question: str,
        mode: str = "hybrid",
        top_k: int = 5,
    ) -> dict:
        """
        Query the knowledge graph.

        Args:
            question: Natural language question
            mode: 'local' (entity graph), 'global' (thematic), 'hybrid' (both), 'naive' (flat)
            top_k: Number of context chunks to retrieve

        Returns:
            dict with op_id, answer, mode, and ledger receipt
        """
        await self._init_rag()
        op_id = str(uuid.uuid4())[:8]

        print(f"\n[TrishulaGraphRAG] Query [{mode}] | OP {op_id}")
        print(f"  Q: {question}")

        try:
            answer = await self._rag.aquery(
                question,
                param=self._QueryParam(mode=mode, top_k=top_k)
            )
            _write_ledger("QUERY", f"[{mode}] Q: {question[:100]} | A: {str(answer)[:100]}", op_id)
            print(f"  ✅ Answer: {str(answer)[:200]}...")
            return {"op_id": op_id, "status": "OK", "mode": mode, "question": question, "answer": answer}
        except Exception as e:
            _write_ledger("QUERY_ERROR", str(e), op_id)
            print(f"  ❌ Query error: {e}")
            return {"op_id": op_id, "status": "ERROR", "error": str(e)}

    async def index_picks_history(self, limit: int = 500) -> dict:
        """
        Index Trishula picks history from SQLite DB into the knowledge graph.
        Pulls from training_data/picks_log.db for multi-hop reasoning.
        """
        import sqlite3
        db_path = Path(r"D:\Trishula-Infra\training_data\picks_log.db")
        if not db_path.exists():
            return {"status": "ERROR", "reason": "picks_log.db not found"}

        conn = sqlite3.connect(str(db_path))
        cur = conn.cursor()
        cur.execute("SELECT * FROM picks LIMIT ?", (limit,))
        rows = cur.fetchall()
        conn.close()

        # Convert rows to natural language for graph indexing
        text_blocks = []
        for row in rows:
            text_blocks.append(f"Pick record: {' | '.join(str(x) for x in row)}")

        combined = "\n".join(text_blocks)
        return await self.index_text(combined, source_label="picks_history_db")


# ── Standalone test ───────────────────────────────────────────────────
if __name__ == "__main__":
    async def main():
        rag = TrishulaGraphRAG()
        r1 = await rag.index_text(
            "The Kansas City Chiefs dominated the 2024 season with a 14-3 record. "
            "Patrick Mahomes threw 26 touchdowns with an 8.9 yards-per-attempt average.",
            source_label="test_insert"
        )
        print(r1)
        r2 = await rag.query("How did the Chiefs perform in 2024?", mode="hybrid")
        print(r2)

    asyncio.run(main())
