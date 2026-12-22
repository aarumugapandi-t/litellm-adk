# Architecture Overview

The **LiteLLM ADK** (Agent Development Kit) is an enterprise-grade agent framework built on top of [LiteLLM](https://github.com/BerriAI/litellm). It decouples autonomous agent reasoning, dynamic tool creation, multi-tenant MCP integrations, and session memory from proprietary vendor APIs.

For the comprehensive architecture document, see [**01. Architecture Overview**](./01-architecture-overview.md).

---

## 1. High-Level Topology

```mermaid
graph TD
    Client["Application / FastAPI Server"] --> Agent["Agent Instance (Orchestrator)"]

    subgraph "ADK Execution Runtime"
        Agent <--> Memory["Conversation & Working Memory + Vector Store"]
        Agent --> Loop["AgentLoop (Reasoning Turns)"]
        Loop --> Context["ContextManager (Assembly & Compaction)"]
        Context --> Router["LiteLLM Universal Router"]
        Loop --> Sandbox["SafeCodeSandbox (AST Security Validator)"]
        Loop --> Tools["ToolExecutor (Built-in + MCP + Connected Apps)"]
        Loop --> HITL["Human-in-the-Loop Approvals"]
    end

    Router --> Providers["100+ LLM Providers (OpenAI, Anthropic, Bedrock, Ollama, Groq)"]
```

---

## 2. Core Subsystems

1. **Agent Engine (`src/litellm_adk/agent/`)**: Multi-turn reasoning loops, declarative configs, tool calling, and Pydantic structured output parsing. See [Agent Framework & Core Loop](./03-agent-framework.md).
2. **Tools, MCP & Connected Apps (`src/litellm_adk/tools/`)**: Typed `@tool` decorators, `DynamicToolSpec`, AST security sandbox, `stdio`/`sse`/`http` MCP clients, OAuth 2.1, `auth_factory`, and encrypted multi-tenant stores. See [Tools & Dynamic Tooling](./04-tools-and-dynamic-tooling.md) and [MCP Transports, OAuth 2.1 & Connected Apps](./09-mcp-and-connected-apps.md).
3. **Memory & Context (`src/litellm_adk/memory/`, `src/litellm_adk/context/`)**: Session-isolated conversation history backends, working memory, and token-aware context compaction. See [Memory & Context Management](./05-memory-context-management.md).
4. **Human-in-the-Loop (`src/litellm_adk/human/`)**: Sensitive action gating, approval audit logging, and asynchronous resumption. See [Human-in-the-Loop & Approvals](./06-human-in-the-loop-and-approvals.md).
5. **Multi-Agent Orchestration (`src/litellm_adk/multiagent/`)**: `Supervisor`, `AgentTeam`, and dynamic handoffs. See [Multi-Agent Orchestration](./07-multi-agent-orchestration.md).
