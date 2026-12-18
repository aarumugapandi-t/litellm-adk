# LiteLLM ADK Documentation

Welcome to the official documentation for the **LiteLLM Agent Development Kit (ADK)** — a production-ready autonomous agent framework built on top of [LiteLLM](https://github.com/BerriAI/litellm).

---

## Documentation Index

| Guide | Description |
|---|---|
| [**1. Architecture Overview**](./01-architecture-overview.md) | High-level system architecture, core topology, design principles, and component interaction. |
| [**2. Getting Started**](./02-getting-started.md) | Installation, environment setup, quick-start guide, and running your first agent. |
| [**3. Agent Framework & Core Loop**](./03-agent-framework.md) | Core `Agent`, `AgentLoop`, multi-turn reasoning, lifecycle states, and declarative execution configuration. |
| [**4. Tools & Dynamic Tooling**](./04-tools-and-dynamic-tooling.md) | Standard tools, `DynamicToolSpec`, AST security validator, safe code sandbox, MCP tools, and registry. |
| [**8. Memory & Context Management**](./08-memory-context-management.md) | Multi-layer memory architecture, storage backends (SQLite, Mongo, Vector), and `ContextManager` sliding window compaction. |
| [**9. Human-in-the-Loop & Approvals**](./09-human-in-the-loop-and-approvals.md) | Safety policies, `ApprovalManager`, sensitive tool intercepts, and asynchronous decision resolution. |
| [**10. Multi-Agent Orchestration & Handoffs**](./10-multi-agent-orchestration.md) | `AgentTeam`, `Supervisor`, hierarchical agents, and dynamic tool handoff protocols. |
| [**11. Middleware, Security & Caching**](./11-middleware-security-caching.md) | PII masking, semantic caching, token tracking, and AST security sandbox guardrails. |
| [**13. MCP Transports, OAuth 2.1 & Connected Apps**](./13-mcp-and-connected-apps.md) | Streamable HTTP MCP, OAuth 2.1 PKCE, encrypted per-user token storage, and multi-tenant Connected Apps. |

---

## Key Architectural Pillars

```mermaid
graph TD
    User["User Prompt / API Request"] --> Agent["Agent Instance"]

    subgraph "LiteLLM ADK Runtime Engine"
        Agent <--> Mem["Multi-Layer Memory & Vector Store"]
        Agent --> Loop["AgentLoop"]
        Loop --> Context["Context Manager (Assembly & Compaction)"]
        Context --> Router["LiteLLM Universal Router"]
        Loop --> Sandbox["Safe Code Sandbox"]
        Loop --> Tools["ToolExecutor (Built-in + MCP + Connected Apps)"]
        Loop --> HITL["Human-in-the-Loop Approvals"]
    end

    Router --> Providers["100+ LLM Providers (OpenAI, Anthropic, Bedrock, Ollama, Groq)"]
```

1. **Universal LLM Compatibility**: Seamlessly interface with 100+ LLMs using unified LiteLLM routing, fallbacks, and retry policies.
2. **MCP & Multi-Tenant Connected Apps**: Connect to `stdio`, `sse`, and Streamable HTTP (`http`) MCP servers with OAuth 2.1 PKCE and encrypted per-user token isolation.
3. **AST-Validated Dynamic Tooling**: Synthesize and execute dynamic Python tools safely in an isolated AST-verified runtime.
4. **Human-in-the-Loop Guardrails**: Intercept sensitive tool calls for synchronous or asynchronous approval.
5. **Cognitive Memory & RAG**: Dual-tier long-term memory (deterministic user profile + episodic vector store), session-isolated conversation history, and semantic retrieval.
