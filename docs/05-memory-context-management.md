# Memory & Context Management

The LiteLLM ADK provides session-scoped conversation memory (`src/litellm_adk/memory/`), vector RAG retrieval (`src/litellm_adk/vector/`), and token-aware context compaction (`src/litellm_adk/context/`) so agents retain conversational context across turns without exceeding model context windows or mutating persisted history.

---

## 1. Memory & Context Architecture

```mermaid
flowchart TD
    UserTurn["User Turn Input"] --> Agent["Agent Orchestrator"]

    subgraph StorageHierarchy ["Session & Knowledge Storage"]
        Agent <--> Scratchpad["1. Native Message Scratchpad<br/>Active turn tool calls & observations"]
        Agent <--> ConvoMem["2. Conversation Memory<br/>Multi-turn session history"]
        Agent <--> VectorMem["3. Vector Store & Retriever<br/>Domain document semantic retrieval"]
    end

    subgraph CompactionPipeline ["Context Assembly & Compaction Pipeline"]
        Agent --> Loop["AgentLoop"]
        Loop --> ContextMgr["ContextManager.assemble_messages()<br/>Token budgeting, RAG placement & compaction"]
        ContextMgr --> Model["LiteLLM Model Gateway"]
    end

    subgraph StorageAdapters ["Conversation Backends"]
        ConvoMem --> SQLite["SQLAlchemy (SQLite, Postgres, MySQL)"]
        ConvoMem --> Mongo["MongoDB Backend"]
        ConvoMem --> FileMem["File Backend"]
        ConvoMem --> InMem["In-Memory Store"]
    end
```

---

## 2. Pluggable Conversation Memory Backends

All conversation storage engines implement `BaseMemory` and are wrapped by `Agent.conversation_memory` (`ConversationMemory`) for session-isolated history management:

### 1. In-Memory Memory (`InMemoryMemory`)
Fast, non-persistent storage suitable for unit tests and stateless microservices:
```python
from litellm_adk.memory import InMemoryMemory

memory = InMemoryMemory()
```

### 2. File Memory (`FileMemory`)
Lightweight JSON file-backed persistence per session:
```python
from litellm_adk.memory import FileMemory

memory = FileMemory(storage_dir="./sessions")
```

### 3. Relational Database Memory (`SQLAlchemyMemory`)
Production-grade persistence supporting SQLite, PostgreSQL, and MySQL:
```python
from litellm_adk.memory import SQLAlchemyMemory

memory = SQLAlchemyMemory(
    db_url="postgresql+asyncpg://user:password@localhost:5432/agent_memory",
    session_id="session_user_4821",
)
```

### 4. Document Database Memory (`MongoDBMemory`)
Horizontally scalable JSON document store:
```python
from litellm_adk.memory import MongoDBMemory

memory = MongoDBMemory(
    connection_string="mongodb://localhost:27017",
    database="adk_memory",
    collection="sessions",
)
```

---

## 3. Working Memory (`WorkingMemory`)

`WorkingMemory` provides a lightweight scratchpad for transient per-run notes and reasoning artifacts that can be cleared between tasks without altering durable conversation history.

---

## 4. Context Management & Window Compaction (`ContextManager`)

The `ContextManager` operates as a pure prompt assembly and token compaction pipeline rather than an I/O storage broker. `Agent` fetches session history and retrieved documents, and `ContextManager.assemble_messages()` formats the payload and enforces hard token boundaries without mutating `ConversationMemory`:

```python
from litellm_adk import Agent
from litellm_adk.context import ContextManager, ContextPolicy, ContextStrategy

context_mgr = ContextManager(
    policy=ContextPolicy(
        max_tokens=4096,                          # Hard context token cap
        strategy=ContextStrategy.SLIDING_WINDOW,  # Sliding window compaction
        preserve_system_prompt=True,              # Never evict system instructions
        preserve_last_n_messages=4,               # Always preserve recent exchanges
        context_placement="user_turn",            # "user_turn" (cache-friendly) or "system_prompt"
    )
)

agent = Agent(
    model="gpt-4o",
    context_manager=context_mgr,
)
```

### Context Configuration, Placement & Compaction

- **Ephemeral RAG Placement (`context_placement`)**:
  - `"user_turn"` (default): Injects `<context>` ephemerally onto the **latest `"user"` turn** (including across multi-step tool iterations where `messages[-1]` is a `"tool"` message, and for multimodal `list` user content) without mutating `ConversationMemory` or busting the `system` prompt prefix cache.
  - `"system_prompt"`: Appends retrieved reference context into `messages[0]` (`system`).
- **Compaction Strategies (`ContextStrategy`)**:
  1. **`SLIDING_WINDOW`**: Evicts the oldest non-system messages once token count exceeds `max_tokens`.
  2. **`SUMMARIZATION`**: Condenses older conversation turns into a summarized context chunk.
  3. **`SEMANTIC_TRUNCATION`**: Removes intermediate tool calling traces while keeping final assistant answers.

---

## 5. Vector Store & RAG Retrieval (`VectorStore`)

Connect vector stores directly to agents for semantic document retrieval (`retrieval_mode` supports `"tool"`, `"pipeline"`, or `"both"`):

```python
from litellm_adk import Agent
from litellm_adk.vector import InMemoryVectorStore, Retriever

vector_store = InMemoryVectorStore()
await vector_store.add_documents([
    "Company refund policy: Returns are accepted within 30 days with receipt.",
    "Shipping policy: Free ground shipping applies to orders over $50.",
])

retriever = Retriever(vector_store=vector_store, top_k=2)

agent = Agent(
    model="gpt-4o",
    retriever=retriever,
    system_prompt="Answer customer policy questions accurately using retrieved knowledge.",
)
```
