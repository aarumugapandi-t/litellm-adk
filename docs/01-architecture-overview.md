# Architecture Overview

The **LiteLLM ADK** (Agent Development Kit) is an enterprise-grade agent framework built on top of [LiteLLM](https://github.com/BerriAI/litellm). It separates autonomous agent reasoning, dynamic tool sandboxing, multi-tenant MCP integrations, and session memory from proprietary vendor APIs.

---

## 1. High-Level System Topology

```mermaid
graph TB
    subgraph ClientLayer ["Application & Client Layer"]
        PythonSDK["Python SDK (Agent / Supervisor)"]
        FastAPIApp["Optional FastAPI Routes (Connected Apps OAuth + /chat)"]
    end

    subgraph AgentRuntime ["Agent Runtime Core"]
        AgentCore["Agent Instance (Orchestrator)"]
        AgentLoop["AgentLoop (Observe -> Decide -> Act)"]
        ContextMgr["ContextManager (Payload Assembly & Compaction)"]
        ToolExec["ToolExecutor & Run-Scoped ToolRegistry"]
        ConnectedApps["ConnectedAppsManager (OAuth 2.1, API Keys, Custom Auth)"]
        ApprovalMgr["ApprovalManager (Human-in-the-Loop)"]
        Sandbox["SafeCodeSandbox (AST Security Validator)"]
    end

    subgraph FoundationLayer ["Foundation & Infrastructure"]
        MemoryLayer["Memory & Vector Store (Conversation, Working, RAG)"]
        TokenStores["Encrypted Token Stores (TokenEncryptor, AESGCMEncryptor, CustomConnectionStore)"]
        LiteLLMRouter["LiteLLM Model Gateway"]
        ModelProviders["100+ Model Providers (OpenAI, Anthropic, Ollama, Cohere, Bedrock)"]
    end

    PythonSDK --> AgentCore
    FastAPIApp --> ConnectedApps
    FastAPIApp --> AgentCore

    AgentCore --> AgentLoop
    AgentCore <--> MemoryLayer
    AgentCore --> ConnectedApps
    ConnectedApps <--> TokenStores
    AgentLoop --> ContextMgr
    ContextMgr --> LiteLLMRouter
    AgentLoop --> ToolExec & ApprovalMgr
    ToolExec --> Sandbox
    LiteLLMRouter --> ModelProviders
```

---

## 2. Core Architectural Principles

### 1. Vendor-Agnostic Model Abstraction
All LLM calls flow through the `LiteLLMModel` gateway. Whether running local open-weights models through Ollama/vLLM or frontier models via OpenAI, Anthropic, Cohere, or AWS Bedrock, agent definitions remain identical.

### 2. Run-Scoped Tool & Tenant Isolation
Shared `Agent` instances hold no user credentials. For multi-tenant applications using `ConnectedAppsManager`, `Agent._prepare_run_tools()` constructs an isolated per-run `ToolRegistry` and `ToolExecutor` containing only tools connected by the active `(tenant_id, user_id)`, backed by encrypted token/credential storage (`TokenEncryptor`, `AESGCMEncryptor`, or custom `EncryptorProtocol` + `CustomConnectionStore`).

### 3. Strict AST Security Sandboxing for Dynamic Tools
User-prompted or LLM-generated Python code cannot run directly in the host process without inspection. `ASTSecurityValidator` validates AST nodes against prohibited modules (`os`, `sys`, `subprocess`, `socket`) and primitives (`eval`, `exec`, dunder introspection) before execution inside `SafeCodeSandbox`.

### 4. Non-Blocking Human-in-the-Loop Intercepts
Tools flagged with `requires_approval=True` pause execution and surface pending approval requests to `ApprovalManager` / `HumanInTheLoop` handlers before sensitive operations run.

---

## 3. Data Flow in an Execution Run

```mermaid
sequenceDiagram
    autonumber
    participant Caller as Application / FastAPI Handler
    participant Agent as Agent & AgentLoop
    participant Context as ContextManager
    participant Apps as ConnectedAppsManager
    participant LLM as LiteLLM Gateway

    Caller->>Agent: ainvoke(prompt, session=Session(user_id=...))
    Agent->>Apps: Resolve per-user connected MCP tools
    Apps-->>Agent: Run-scoped ToolRegistry + ToolExecutor
    Agent->>Context: assemble_messages(history, retrieved_docs)
    Context-->>Agent: Compacted message payload
    Agent->>LLM: acompletion(messages, tool_defs)
    alt LLM requests tool call
        LLM-->>Agent: tool_calls
        Agent->>Agent: Check ApprovalManager + execute tool
        Agent->>LLM: Send tool result
        LLM-->>Agent: Final response
    end
    Agent-->>Caller: AgentResult (text, tool_calls, usage)
```

---

## 4. Subsystem Breakdown

| Subsystem | Package Path | Primary Responsibilities |
|---|---|---|
| **Agent Engine** | `src/litellm_adk/agent/` | Multi-turn reasoning loop, declarative configs, tool call orchestration, and structured output self-repair. |
| **Tools, MCP & Connected Apps** | `src/litellm_adk/tools/` | `@tool` decorators, AST security validation, `SafeCodeSandbox`, `stdio`/`sse`/`http` MCP clients, OAuth 2.1, `auth_factory`, and encrypted multi-tenant stores (`TokenEncryptor`, `AESGCMEncryptor`, `CustomConnectionStore`). |
| **Memory & Storage** | `src/litellm_adk/memory/`, `src/litellm_adk/vector/` | Session-isolated conversation history backends (`InMemoryMemory`, `FileMemory`, `SQLAlchemyMemory`, `MongoDBMemory`), `WorkingMemory`, and RAG vector search. |
| **Context Management** | `src/litellm_adk/context/` | Token budget enforcement, message payload assembly, ephemeral RAG placement (`user_turn` vs `system_prompt`), and sliding-window/summarization compaction. |
| **Safety & Approvals** | `src/litellm_adk/approval/`, `src/litellm_adk/human/` | Human-in-the-loop decision gating, pending approval storage, and resumption handlers. |
| **Multi-Agent** | `src/litellm_adk/multiagent/` | Hierarchical supervisor networks, agent teams, and bidirectional delegation handoffs. |
