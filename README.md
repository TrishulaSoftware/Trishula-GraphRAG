# 🔱 Trishula-GraphRAG

**Sovereign Dual-Level Knowledge Graph RAG Engine**

Trishula-GraphRAG is a local-first knowledge graph retrieval system built on [LightRAG](https://github.com/HKUDS/LightRAG). It provides dual-level retrieval — low-level named entity extraction combined with high-level thematic relationship mapping — at 10–100x lower cost than Microsoft's GraphRAG implementation.

## Features

- 🕸️ **Dual-level retrieval** — entity graph (local) + thematic communities (global) + hybrid mode
- ⚡ **10–100x cheaper** than Microsoft GraphRAG for equivalent graph indexing
- 🏠 **Fully local** — Ollama LLM + FastEmbed embeddings, zero cloud dependency
- 🔍 **Multi-hop reasoning** — answers complex relational questions flat vector search cannot
- 📦 **Qdrant-backed** — graph stored alongside existing vector collections
- 📋 **Audit trail** — JSONL ledger receipt on every index and query operation

## Quick Start

```bash
pip install trishula-graphrag
pip install lightrag-hku fastembed
```

```python
from trishula_graph_rag import TrishulaGraphRAG
import asyncio

rag = TrishulaGraphRAG(llm_model="llama3.2:3b")

async def main():
    # Index documents
    await rag.index_text(
        "The Kansas City Chiefs went 14-3 in 2024. Patrick Mahomes threw "
        "26 touchdowns with a 67.8% completion rate.",
        source_label="nfl_2024"
    )

    # Query with hybrid retrieval
    result = await rag.query(
        "What were the Chiefs' key offensive statistics?",
        mode="hybrid"   # local | global | hybrid | naive
    )
    print(result["answer"])

asyncio.run(main())
```

## Query Modes

| Mode | Best For |
|---|---|
| `local` | Specific entity lookups ("What did Mahomes throw?") |
| `global` | Thematic questions ("What were the season trends?") |
| `hybrid` | Best of both — recommended default |
| `naive` | Flat retrieval — no graph, baseline comparison |

## Requirements

- Python 3.10+
- `pip install lightrag-hku fastembed`
- [Ollama](https://ollama.com) running locally

## License

MIT — see [LICENSE](LICENSE)
