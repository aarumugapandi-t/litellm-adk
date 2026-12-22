"""LiteLLM ADK - Production-Ready Multi-Agent Framework on top of LiteLLM."""

# Core orchestrator and configurations
from .agent import (
    Agent,
    AgentConfig,
    AgentLifecycleState,
    AgentLoop,
    AgentResult,
    AgentState,
    ExecutionConfig,
    LiteLLMAgent,
    OutputParser,
    ToolCallRecord,
)

# Models
from .models import (
    LiteLLMModel,
    Model,
    ModelConfig,
    ModelResponse,
    ModelStreamChunk,
    ModelUsage,
)

# Tools
from .tools import (
    AESGCMEncryptor,
    AppNotConnectedError,
    BaseMCPClient,
    ConnectStartResult,
    ConnectedAppConfigError,
    ConnectedAppSpec,
    ConnectedAppsManager,
    ConnectionBackend,
    CustomConnectionStore,
    EncryptedConnectionBackend,
    EncryptedConnectionEnvelope,
    EncryptedOAuthStateEnvelope,
    EncryptorProtocol,
    FileTokenStorage,
    InMemoryTokenStorage,
    LoopbackOAuthServer,
    MCPOAuthConfig,
    MCPTool,
    MCPServerConfig,
    MemoryConnectionBackend,
    OAuthPendingState,
    OAuthStateError,
    RedisConnectionBackend,
    SQLAlchemyConnectionBackend,
    SSEMCPClient,
    ScopedUserTokenStorage,
    StdioMCPClient,
    StoredConnectionRecord,
    StreamableHTTPMCPClient,
    TokenEncryptor,
    Tool,
    ToolExecutor,
    ToolPermission,
    ToolRegistry,
    UserConnectionInfo,
    UserScopedCredentialAuth,
    UserScopedOAuthAuth,
    create_connections_router,
    create_mcp_client,
    create_mcp_oauth_provider,
    create_mcp_tool,
    discover_http_mcp_tools,
    mount_connected_apps,
    discover_mcp_tools,
    discover_sse_mcp_tools,
    discover_stdio_mcp_tools,
    generate_tool_schema,
    tool,
    tool_registry,
)



# Multi-layer Memory
from .memory import (
    BaseMemory,
    ConversationMemory,
    FileMemory,
    InMemoryMemory,
    MemoryStore,
    MongoDBMemory,
    SQLAlchemyMemory,
    WorkingMemory,
)

# Vector Store & RAG
from .vector import (
    Embedder,
    InMemoryVectorStore,
    LiteLLMEmbedder,
    RetrievalConfig,
    Retriever,
    SimpleEmbedder,
    VectorItem,
    VectorSearchResult,
    VectorStore,
)

# Context Management
from .context import (
    ContextItem,
    ContextManager,
    ContextPolicy,
    ContextStrategy,
    ContextWindow,
)

# Human in the Loop
from .human import (
    ApprovalDecision,
    ApprovalManager,
    BaseApprovalManager,
    CallbackHumanLoop,
    ConsoleHumanLoop,
    HumanInTheLoop,
    InMemoryApprovalManager,
    SQLiteApprovalManager,
)

# Events & Streaming
from .events import (
    AgentErrorEvent,
    AgentFinished,
    AgentStarted,
    Event,
    EventBus,
    HumanApprovalRequired,
    MemoryCreated,
    MemoryRetrieved,
    TextDelta,
    ToolCallCompleted,
    ToolCallFailed,
    ToolCallStarted,
)

# Middleware
from .middleware import (
    LoggingMiddleware,
    Middleware,
    MiddlewarePipeline,
    PIIScrubbingMiddleware,
)

# Multi-Agent
from .multiagent import (
    AgentTeam,
    AgentTool,
    Supervisor,
    agent_as_tool,
)

# Sessions & Persistence
from .persistence import (
    InMemoryRunStore,
    InMemorySessionStore,
    RunStore,
    SessionStore,
)
from .session import Session, current_user_id, current_session_id

# Observability & Config
from .config import create_litellm_router, load_litellm_config, settings
from .observability import (
    CostTracker,
    RunMetrics,
    Usage,
    adk_logger,
    get_tracer,
    setup_litellm_telemetry,
    trace_span,
)

# Security & Caching
from .caching import CacheManager
from .security import PIIScrubber

# Exceptions
from .exceptions import (
    AgentError,
    BudgetExceededError,
    ContextLimitError,
    ExecutionTimeoutError,
    HumanInterventionError,
    MaxIterationsError,
    MemoryError,
    ModelError,
    OutputValidationError,
    ToolError,
    ToolPermissionError,
    ToolTimeoutError,
    VectorStoreError,
)


# Initialize opentelemetry automatically
setup_litellm_telemetry()

__all__ = [
    # Core Agent
    "Agent",
    "LiteLLMAgent",
    "AgentConfig",
    "ExecutionConfig",
    "AgentLoop",
    "AgentResult",
    "ToolCallRecord",
    "AgentState",
    "AgentLifecycleState",
    "OutputParser",
    # Models
    "Model",
    "ModelConfig",
    "LiteLLMModel",
    "ModelResponse",
    "ModelStreamChunk",
    "ModelUsage",
    # Tools
    "tool",
    "tool_registry",
    "Tool",
    "ToolRegistry",
    "ToolExecutor",
    "ToolPermission",
    "generate_tool_schema",
    "MCPTool",
    "BaseMCPClient",
    "StdioMCPClient",
    "SSEMCPClient",
    "StreamableHTTPMCPClient",
    "MCPServerConfig",
    "MCPOAuthConfig",
    "FileTokenStorage",
    "InMemoryTokenStorage",
    "LoopbackOAuthServer",
    "create_mcp_oauth_provider",
    "create_mcp_client",
    "create_mcp_tool",
    "discover_mcp_tools",
    "discover_stdio_mcp_tools",
    "discover_sse_mcp_tools",
    "discover_http_mcp_tools",
    "TokenEncryptor",
    "AESGCMEncryptor",
    "EncryptorProtocol",
    "ConnectionBackend",
    "CustomConnectionStore",
    "EncryptedConnectionBackend",
    "EncryptedConnectionEnvelope",
    "EncryptedOAuthStateEnvelope",
    "MemoryConnectionBackend",
    "SQLAlchemyConnectionBackend",
    "RedisConnectionBackend",
    "ScopedUserTokenStorage",
    "StoredConnectionRecord",
    "OAuthPendingState",
    "ConnectedAppSpec",
    "ConnectedAppsManager",
    "ConnectStartResult",
    "UserConnectionInfo",
    "UserScopedCredentialAuth",
    "UserScopedOAuthAuth",
    "AppNotConnectedError",
    "ConnectedAppConfigError",
    "OAuthStateError",
    "create_connections_router",
    "mount_connected_apps",
    # Context
    "ContextManager",
    "ContextPolicy",
    "ContextStrategy",
    "ContextItem",
    "ContextWindow",
    # Memory
    "BaseMemory",
    "MemoryStore",
    "WorkingMemory",
    "ConversationMemory",
    "InMemoryMemory",
    "FileMemory",
    "MongoDBMemory",
    "SQLAlchemyMemory",
    # Vector & RAG
    "VectorStore",
    "VectorItem",
    "VectorSearchResult",
    "Embedder",
    "LiteLLMEmbedder",
    "SimpleEmbedder",
    "Retriever",
    "RetrievalConfig",
    "InMemoryVectorStore",
    # HITL
    "HumanInTheLoop",
    "ApprovalDecision",
    "ConsoleHumanLoop",
    "CallbackHumanLoop",
    "ApprovalManager",
    "BaseApprovalManager",
    "InMemoryApprovalManager",
    "SQLiteApprovalManager",
    # Events
    "EventBus",
    "Event",
    "AgentStarted",
    "AgentFinished",
    "AgentErrorEvent",
    "TextDelta",
    "ToolCallStarted",
    "ToolCallCompleted",
    "ToolCallFailed",
    "HumanApprovalRequired",
    "MemoryRetrieved",
    "MemoryCreated",
    # Middleware
    "Middleware",
    "MiddlewarePipeline",
    "LoggingMiddleware",
    "PIIScrubbingMiddleware",
    # Multi-Agent
    "AgentTool",
    "agent_as_tool",
    "AgentTeam",
    "Supervisor",
    # Sessions & Persistence
    "Session",
    "current_user_id",
    "current_session_id",
    "SessionStore",
    "RunStore",
    "InMemorySessionStore",
    "InMemoryRunStore",
    # Observability & Config
    "settings",
    "load_litellm_config",
    "create_litellm_router",
    "adk_logger",
    "get_tracer",
    "setup_litellm_telemetry",
    "trace_span",
    "Usage",
    "RunMetrics",
    "CostTracker",
    # Security & Caching
    "CacheManager",
    "PIIScrubber",
    # Exceptions
    "AgentError",
    "BudgetExceededError",
    "ModelError",
    "ToolError",
    "ToolTimeoutError",
    "ToolPermissionError",
    "MemoryError",
    "VectorStoreError",
    "HumanInterventionError",
    "ContextLimitError",
    "OutputValidationError",
    "MaxIterationsError",
    "ExecutionTimeoutError",
]
