# Memory & Context Management

The LiteLLM ADK provides a multi-layer memory architecture (`src/litellm_adk/memory/`) and context compaction engine (`src/litellm_adk/context/`) to ensure agents retain conversational context across turns without exceeding LLM context windows or incurring runaway token costs.

---

## 1. Cognitive Memory Architecture

```mermaid
flowchart TD
    UserTurn["User Turn Input"] --> Agent["Agent Orchestrator"]
    
    subgraph StorageHierarchy ["Storage & Retrieval Hierarchy"]
        Agent <--> Scratchpad["1. Native Message Scratchpad<br/>Active turn tool calls & observations"]
        Agent <--> ConvoMem["2. Conversation Memory<br/>Multi-turn session history"]
        Agent <--> LongTermMem["3. Long-Term Cognitive Memory<br/>Deterministic Profile & Episodic Vector"]
        Agent <--> VectorMem["4. Vector Store & Retriever<br/>Domain document semantic retrieval"]
    end
    
    subgraph CompactionPipeline ["Context Assembly & Compaction Pipeline"]
        Agent --> Loop["AgentLoop"]
        Loop --> ContextMgr["ContextManager.assemble_messages()<br/>Token budgeting, placement & compaction"]
        ContextMgr --> Model["LiteLLM Model Gateway"]
    end
    
    subgraph StorageAdapters ["Storage Adapters"]
        ConvoMem --> SQLite["SQLAlchemy (SQLite, Postgres, MySQL)"]
        ConvoMem --> Mongo["MongoDB Backend"]
        ConvoMem --> InMem["In-Memory Store"]
        LongTermMem --> SQLite
        LongTermMem --> Mongo
        LongTermMem --> InMem
    end
```

---

## 2. Pluggable Memory Adapters

All storage engines implement `BaseMemory`:

### 1. In-Memory Memory (`InMemoryMemory`)
Fast, non-persistent storage suitable for unit tests and stateless microservices:
```python
from litellm_adk.memory import InMemoryMemory

memory = InMemoryMemory()
```

### 2. Relational Database Memory (`SQLAlchemyMemory`)
Production-grade persistence supporting SQLite, PostgreSQL, MySQL:
```python
from litellm_adk.memory import SQLAlchemyMemory

memory = SQLAlchemyMemory(
    db_url="postgresql+asyncpg://user:password@localhost:5432/agent_memory",
    session_id="session_user_4821",
)
```

### 3. Document Database Memory (`MongoDBMemory`)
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

## 3. Dual-Tier Long-Term Cognitive Memory (`LongTermMemory`)

`LongTermMemory` persists user facts, preferences, and historical interactions across independent sessions. It decouples memory into two specialized tiers:

### Tier 1: Deterministic User Profile Store (`ProfilePolicy`)
Multi-tenant key-value attributes (user persona, formatting requirements, constraints) strictly partitioned by `user_id`. When an agent turn begins with `user_id`, these profile attributes are loaded into context, guaranteeing adherence to user preferences without relying on probabilistic semantic retrieval.

To prevent token bloat as profile attributes accumulate, [`ProfilePolicy`](file:///d:/KiBO/litellm-adk/src/litellm_adk/memory/policy.py) enforces strict token limits and pinned key guarantees:

```python
from litellm_adk.memory import LongTermMemory, ProfilePolicy

policy = ProfilePolicy(
    max_profile_tokens=500,                                         # Hard token cap on profile context
    always_include_keys={"role", "response_format", "safety_rules"}, # Pinned attributes never evicted
    gating_strategy="keyword",                                     # Relevance-gated if attributes exceed budget
)

memory = LongTermMemory(profile_policy=policy)

# Store deterministic persona attributes for user_123
await memory.add_profile_attribute(
    user_id="user_123",
    key="response_format",
    value="Always respond in concise bullet points with Python code blocks.",
    priority=5,
)

profile = await memory.get_profile("user_123")
```

### Tier 2: Episodic Semantic Vector Store with Tri-Factor Scoring
Unstructured conversational memory, historical decisions, and notes embedded into a `VectorStore`. The retrieval engine ranks candidates using a composite tri-factor scoring function:

$$\text{Score}(m) = w_{\text{sim}} \cdot \text{Similarity} + w_{\text{rec}} \cdot e^{-\lambda \Delta t} + w_{\text{sal}} \cdot \text{Salience}$$

- **Exponential Recency Decay**: Recent decisions outrank older, superseded records.
- **Access Reinforcement**: Every recall automatically refreshes `last_accessed_at` and increments `access_count`.

```python
from litellm_adk.memory import LongTermMemory, MemoryPolicy
from litellm_adk.vector import InMemoryVectorStore

vector_store = InMemoryVectorStore()
episodic_policy = MemoryPolicy(
    similarity_weight=0.4,
    recency_weight=0.4,
    salience_weight=0.2,
    decay_rate_per_hour=0.01,
    auto_reinforce=True,
)

memory = LongTermMemory(
    episodic_store=vector_store,
    episodic_policy=episodic_policy,
)

# Store episodic memory chunks with salience metadata
await memory.add_episodic_memory(
    user_id="user_123",
    content="User migrated production databases from MongoDB to PostgreSQL on AWS RDS in Q3.",
    salience=8.0,
)

# Tri-factor semantic retrieval filtered by user_id
relevant_notes = await memory.search_episodic_memory(
    user_id="user_123",
    query="What database technology does the user deploy in production?",
    limit=3,
)
```

### Tier 3: Model-Driven Extraction & Memory Consolidation

- **`SaveMemoryTool`**: Equips the agent with an explicit tool to record durable user preferences or architectural decisions during reasoning turns, preventing raw conversational chatter from being embedded.
- **`MemoryConsolidator`**: Asynchronous / on-demand pipeline that deduplicates profile attributes and archives low-utility, stale episodic memories older than a configurable threshold.

```python
from litellm_adk import Agent
from litellm_adk.memory import create_save_memory_tool

save_tool = create_save_memory_tool(memory)
agent = Agent(model="gpt-4o", long_term_memory=memory, tools=[save_tool])

# Run periodic background consolidation
report = await agent.consolidate_memory(user_id="user_123", archive_stale_days=30.0)
```

---

## 4. Context Management & Window Compaction (`ContextManager`)

The `ContextManager` operates as a pure prompt assembly and token compaction pipeline rather than an I/O storage broker. While the `Agent` queries conversation history, user profiles, and vector stores, the `ContextManager` formats the prompt payload via `assemble_messages()` and enforces hard token boundaries:

```python
from litellm_adk.context import ContextManager, ContextPolicy, ContextStrategy

context_mgr = ContextManager(
    policy=ContextPolicy(
        max_tokens=4096,                          # Hard context token cap
        strategy=ContextStrategy.SLIDING_WINDOW,  # Sliding window compaction
        preserve_system_prompt=True,              # Never evict system instructions
        preserve_last_n_messages=4,               # Always preserve recent exchanges
        memory_placement="system_prompt",         # "system_prompt" or "user_turn"
    )
)

agent = Agent(
    model="gpt-4o",
    context_manager=context_mgr,
)
```

### Context Configuration & Compaction

- **Memory Placement (`memory_placement`)**: Dictates where deterministic profiles, episodic memories, and retrieved documents are injected. Set to `"system_prompt"` to append constraints directly to system instructions, or `"user_turn"` to include context in the user's turn prompt.
- **Compaction Strategies (`ContextStrategy`)**:
  1. **`SLIDING_WINDOW`**: Evicts the oldest non-system messages once token count exceeds `max_tokens`.
  2. **`SUMMARIZATION`**: Uses a background LLM call to condense older conversation turns into a summarized context chunk.
  3. **`SEMANTIC_TRUNCATION`**: Removes intermediate tool calling traces while keeping final assistant answers.

---

## 5. Vector Store & RAG Retrieval (`VectorStore`)

Connect vector stores directly to agents for semantic document retrieval:

```python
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
