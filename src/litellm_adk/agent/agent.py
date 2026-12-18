"""Primary Agent orchestrator coordinating modular specialized components."""

import asyncio
import inspect
import os
from typing import Any, AsyncIterator, Callable, Dict, Iterator, List, Optional, Set, Type, Union
import uuid
from pydantic import BaseModel
import yaml

from ..config.settings import settings
from ..context.manager import ContextManager
from ..context.policy import ContextPolicy
from ..events.bus import EventBus
from ..events.types import (
    AgentErrorEvent, AgentFinished, AgentStarted, Event, HumanApprovalRequired,
    TextDelta, ToolCallCompleted, ToolCallFailed, ToolCallStarted,
)
from ..human.approval import ApprovalManager, InMemoryApprovalManager
from ..human.base import HumanInTheLoop
from ..memory.base import BaseMemory
from ..memory.conversation import ConversationMemory
from ..memory.in_memory import InMemoryMemory
from ..memory.long_term import LongTermMemory
from ..memory.working import WorkingMemory
from ..middleware.base import Middleware, MiddlewarePipeline
from ..middleware.logging import LoggingMiddleware
from ..middleware.security import PIIScrubbingMiddleware
from ..models.base import Model
from ..models.config import ModelConfig
from ..models.litellm import LiteLLMModel
from ..observability.logger import adk_logger
from ..session.session import Session
from ..tools.base import Tool
from ..tools.executor import ToolExecutor
from ..tools.mcp import BaseMCPClient, MCPTool, create_mcp_client, create_mcp_tool
from ..tools.permissions import ToolPermission
from ..tools.registry import ToolRegistry, tool_registry
from ..vector.base import VectorStore
from ..vector.retriever import RetrievalConfig, Retriever
from .config import AgentConfig, ExecutionConfig
from .loop import AgentLoop
from .result import AgentResult


class AgentStream:
    """Stream wrapper providing both asynchronous (`async for`) and synchronous (`for`) iteration."""

    def __init__(self, async_generator_func: Callable[[], AsyncIterator[Any]]):
        self._generator_func = async_generator_func

    def __aiter__(self) -> AsyncIterator[Any]:
        return self._generator_func()

    def __iter__(self) -> Iterator[Any]:
        import queue
        import threading

        q: queue.Queue = queue.Queue(maxsize=100)
        sentinel = object()

        def _worker():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            async def _run():
                try:
                    async for item in self._generator_func():
                        q.put(item)
                except Exception as ex:
                    q.put(ex)
                finally:
                    q.put(sentinel)
            try:
                loop.run_until_complete(_run())
            finally:
                loop.close()

        t = threading.Thread(target=_worker, daemon=True)
        t.start()

        while True:
            item = q.get()
            if item is sentinel:
                break
            if isinstance(item, Exception):
                raise item
            yield item


class Agent:
    """Production Agent framework orchestrating independent specialized components."""

    def __init__(
        self,
        name: str = "Assistant",
        description: str = "A helpful AI assistant.",
        model: Optional[Union[str, ModelConfig, Model]] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        system_prompt: Union[str, Callable[[Any], str]] = "You are a helpful assistant.",
        developer_prompt: Optional[str] = None,
        instructions: Optional[str] = None,
        tools: Optional[List[Any]] = None,
        memory: Optional[BaseMemory] = None,
        working_memory: Optional[WorkingMemory] = None,
        long_term_memory: Optional[LongTermMemory] = None,
        vector_store: Optional[VectorStore] = None,
        retriever: Optional[Retriever] = None,
        vector_search_threshold: Optional[float] = None,
        retrieval_config: Optional[RetrievalConfig] = None,
        human_in_the_loop: Optional[HumanInTheLoop] = None,
        context_manager: Optional[ContextManager] = None,
        event_bus: Optional[EventBus] = None,
        middleware: Optional[Union[List[Middleware], MiddlewarePipeline]] = None,
        execution_config: Optional[ExecutionConfig] = None,
        max_context_tokens: Optional[int] = None,
        fallbacks: Optional[List[Union[str, Dict[str, Any]]]] = None,
        sub_agents: Optional[Union[List[Any], Dict[str, Any]]] = None,
        approval_manager: Optional[Any] = None,
        scrub_pii: bool = False,
        use_global_tools: bool = False,
        response_model: Optional[Type[BaseModel]] = None,
        vision_cache: Optional[Any] = None,
        config: Optional[AgentConfig] = None,
        policy_engine: Optional[Any] = None,
        router: Optional[Any] = None,
        model_list: Optional[List[Dict[str, Any]]] = None,
        caching: bool = False,
        cache_params: Optional[Dict[str, Any]] = None,
        max_budget: Optional[float] = None,
        mcp_servers: Optional[List[Union[str, Dict[str, Any], Any]]] = None,
        connected_apps: Optional[Any] = None,
        connected_app_ids: Optional[List[str]] = None,
        tenant_id: Optional[str] = None,
        unconnected_app_policy: Optional[str] = None,
        retrieval_mode: Optional[str] = None,
        retrieval_strategy: Optional[str] = None,
        retrieval_tool_name: Optional[str] = None,
        retrieval_tool_description: Optional[str] = None,
        parallel_tool_calls: Optional[bool] = None,
        episodic_memory: Optional[Any] = None,
        **kwargs: Any,
    ):
        # 1. Resolve configuration from model or explicit arguments
        if config:
            name = config.name
            description = config.description
            model = config.model or model
            api_key = config.api_key or api_key
            base_url = config.base_url or base_url
            system_prompt = config.system_prompt or system_prompt
            developer_prompt = config.developer_prompt or developer_prompt
            instructions = config.instructions or instructions
            tools = config.tools or tools
            max_context_tokens = config.max_context_tokens or max_context_tokens
            fallbacks = config.fallbacks or fallbacks
            sub_agents = config.sub_agents or sub_agents
            scrub_pii = config.scrub_pii or scrub_pii
            use_global_tools = config.use_global_tools or use_global_tools
            execution_config = config.execution or execution_config
            router = getattr(config, "router", None) or router
            model_list = getattr(config, "model_list", None) or model_list
            caching = getattr(config, "caching", False) or caching
            cache_params = getattr(config, "cache_params", None) or cache_params
            max_budget = getattr(config, "max_budget", None) or max_budget
            mcp_servers = getattr(config, "mcp_servers", None) or mcp_servers
            connected_apps = getattr(config, "connected_apps", None) or connected_apps
            connected_app_ids = getattr(config, "connected_app_ids", None) or connected_app_ids
            tenant_id = getattr(config, "tenant_id", None) or tenant_id
            unconnected_app_policy = getattr(config, "unconnected_app_policy", None) or unconnected_app_policy
            if vector_search_threshold is None:
                vector_search_threshold = getattr(config, "vector_search_threshold", None)
            if retrieval_config is None:
                retrieval_config = getattr(config, "retrieval_config", None)
            if parallel_tool_calls is None:
                parallel_tool_calls = getattr(config, "parallel_tool_calls", None)
            if retrieval_mode is None:
                retrieval_mode = getattr(config, "retrieval_mode", None)
            if retrieval_strategy is None:
                retrieval_strategy = getattr(config, "retrieval_strategy", None)
            if retrieval_tool_name is None:
                retrieval_tool_name = getattr(config, "retrieval_tool_name", None)
            if retrieval_tool_description is None:
                retrieval_tool_description = getattr(config, "retrieval_tool_description", None)
            kwargs.update(config.extra_kwargs)

        if kwargs:
            adk_logger.warning(
                "Unrecognized keyword arguments passed to LiteLLMAgent: %s. "
                "Please verify argument spelling against the LiteLLMAgent constructor or AgentConfig.",
                list(kwargs.keys()),
            )

        if execution_config is None:
            execution_config = ExecutionConfig(max_budget=max_budget)
        elif max_budget is not None and execution_config.max_budget is None:
            execution_config.max_budget = max_budget

        if parallel_tool_calls is not None:
            execution_config.parallel_tool_calls = parallel_tool_calls

        self.name = name
        self.description = description
        self.system_prompt = system_prompt
        self.developer_prompt = developer_prompt
        self.instructions = instructions
        self.execution_config = execution_config
        self.response_model = response_model
        self.vision_cache = vision_cache
        self.sub_agents: Dict[str, Any] = {}
        self.api_key = api_key or settings.api_key
        self.base_url = base_url or settings.base_url
        self.policy_engine = policy_engine or kwargs.get("policy_engine")
        self.scrub_pii = scrub_pii
        self.total_cost_usd: float = 0.0
        self.total_tokens_used: int = 0

        # 2. Model gateway initialization
        resolved_model_name = model or settings.model
        if hasattr(resolved_model_name, "generate") or isinstance(resolved_model_name, Model):
            self.model: Model = resolved_model_name
        elif isinstance(resolved_model_name, ModelConfig):
            self.model = LiteLLMModel(resolved_model_name)
        else:
            model_cfg = ModelConfig(
                model=str(resolved_model_name),
                api_key=api_key or settings.api_key,
                api_base=base_url or settings.base_url,
                fallbacks=fallbacks,
                router=router,
                model_list=model_list,
                caching=caching,
                cache_params=cache_params,
                extra_kwargs=kwargs,
            )
            self.model = LiteLLMModel(model_cfg)

        # 3. Memory systems
        self.conversation_memory = ConversationMemory(backend=memory or InMemoryMemory())
        self.long_term_memory = long_term_memory or LongTermMemory()
        self.episodic_memory = episodic_memory

        # 4. Context management
        resolved_context_tokens = max_context_tokens or getattr(settings, "max_context_tokens", None)
        ctx_policy = ContextPolicy(max_tokens=resolved_context_tokens)
        self.context_manager = context_manager or ContextManager(policy=ctx_policy)

        # 5. Tool registry & executor
        self.tool_registry = ToolRegistry()
        if use_global_tools:
            for t_name, t_obj in tool_registry._tools.items():
                self.tool_registry.register_tool(t_obj)

        if tools:
            self._register_provided_tools(tools)

        self.mcp_servers: List[Any] = list(mcp_servers) if mcp_servers else []
        self.connected_apps = connected_apps
        self.connected_app_ids = list(connected_app_ids) if connected_app_ids else None
        self.tenant_id = tenant_id
        self.unconnected_app_policy = (unconnected_app_policy or "hide").lower()
        self._mcp_clients: List[Any] = []
        self._mcp_initialized: bool = False
        self._mcp_init_lock: Optional[asyncio.Lock] = None

        if self.mcp_servers:
            self._mount_provided_mcp_servers(self.mcp_servers)

        self.tool_executor = ToolExecutor(registry=self.tool_registry)

        # 6. Vector store & Retrieval
        self.vector_store = vector_store
        self.retrieval_mode = (retrieval_mode or "tool").lower()
        self.retrieval_tool_name = retrieval_tool_name or "search_knowledge_base"
        self.retrieval_tool_description = retrieval_tool_description

        if retriever:
            self.retriever = retriever
            if retrieval_strategy and hasattr(self.retriever, "config"):
                self.retriever.config.strategy = retrieval_strategy
        elif vector_store:
            embedder = None
            if hasattr(vector_store, "embed") and hasattr(vector_store, "embed_batch"):
                embedder = vector_store  # type: ignore
            elif hasattr(vector_store, "embedder"):
                embedder = getattr(vector_store, "embedder")

            r_config = retrieval_config or RetrievalConfig()
            if vector_search_threshold is not None:
                r_config.similarity_threshold = vector_search_threshold
            if retrieval_strategy is not None:
                r_config.strategy = retrieval_strategy

            self.retriever = Retriever(
                vector_store=vector_store,
                embedder=embedder,
                config=r_config,
                strategy=retrieval_strategy,
                mode=self.retrieval_mode,
            )
        else:
            self.retriever = None

        # Auto-mount retrieval tool if mode is 'tool' or 'both'
        if self.retriever and self.retrieval_mode in ("tool", "both"):
            tool_name = self.retrieval_tool_name or "search_knowledge_base"
            if self.tool_registry.get_tool(tool_name) is None:
                r_tool = self.retriever.to_tool(
                    name=tool_name,
                    description=self.retrieval_tool_description,
                )
                self.tool_registry.register_tool(r_tool)

        # 7. Human in the loop
        if human_in_the_loop:
            self.human_in_the_loop = human_in_the_loop
        elif approval_manager:
            self.human_in_the_loop = approval_manager
        else:
            self.human_in_the_loop = InMemoryApprovalManager()

        # 8. Event bus
        self.event_bus = event_bus or EventBus()

        # 9. Middleware pipeline
        if isinstance(middleware, MiddlewarePipeline):
            self.middleware = middleware
        else:
            self.middleware = MiddlewarePipeline(middlewares=list(middleware or []))

        # Add default middlewares if requested
        if scrub_pii:
            self.middleware.add(PIIScrubbingMiddleware())

        # 10. Execution loop
        self.loop = AgentLoop(
            model=self.model,
            tool_executor=self.tool_executor,
            context_manager=self.context_manager,
            event_bus=self.event_bus,
            middleware=self.middleware,
            execution_config=execution_config or ExecutionConfig(),
            human_in_the_loop=self.human_in_the_loop,
            agent=self,
        )

        # 11. Register sub-agents
        if sub_agents:
            self._register_subagents(sub_agents)

    def _register_provided_tools(self, tools: List[Any]) -> None:
        """Resolves tool references (functions, names, tool objects, dictionaries)."""
        for item in tools:
            if isinstance(item, Tool):
                self.tool_registry.register_tool(item)
            elif isinstance(item, str):
                # Look up in global registry
                found = tool_registry.get_tool(item)
                if found:
                    self.tool_registry.register_tool(found)
                else:
                    adk_logger.warning(f"Tool named '{item}' not found in global registry.")
            elif callable(item):
                self.tool_registry.register(item)
            elif isinstance(item, dict):
                # 1. Check if dictionary contains dynamic tool code
                if "code" in item:
                    try:
                        from ..tools.dynamic_tool import DynamicToolSpec, create_dynamic_tool_instance
                        spec = DynamicToolSpec(
                            name=item.get("name") or item.get("tool_name", "custom_dynamic_tool"),
                            description=item.get("description", "Dynamic tool"),
                            parameters=item.get("parameters", {}),
                            code=item["code"],
                            timeout_seconds=float(item.get("timeout_seconds", 10.0)),
                            approval_required=bool(item.get("approval_required", False)),
                        )
                        dyn_tool = create_dynamic_tool_instance(spec)
                        self.tool_registry.register_tool(dyn_tool)
                        continue
                    except Exception as e:
                        adk_logger.warning(f"Failed to instantiate DynamicTool from dict spec: {e}")

                # 2. Check if named tool is registered in global registry
                fn = item.get("function", item)
                t_name = fn.get("name") or item.get("name", "custom_tool")
                registered_tool = tool_registry.get_tool(t_name)
                if registered_tool:
                    self.tool_registry.register_tool(registered_tool)
                    continue

                t_desc = fn.get("description", "")
                t_params = fn.get("parameters", {})
                dummy_tool = Tool(
                    func=lambda **kw: "Tool executed",
                    name=t_name,
                    description=t_desc,
                    parameters=t_params,
                )
                self.tool_registry.register_tool(dummy_tool)

    def _register_subagents(self, sub_agents: Union[List[Any], Dict[str, Any]]) -> None:
        """Registers subagents and wraps them as tools for this agent."""
        sub_list = sub_agents.values() if isinstance(sub_agents, dict) else sub_agents
        for sa in sub_list:
            if isinstance(sa, Agent):
                agent_instance = sa
            elif isinstance(sa, AgentConfig):
                agent_instance = Agent(config=sa)
            elif isinstance(sa, dict):
                agent_instance = Agent(config=AgentConfig(**sa))
            else:
                agent_instance = sa

            sa_name = getattr(agent_instance, "name", str(uuid.uuid4()))
            self.sub_agents[sa_name] = agent_instance

    @staticmethod
    def _is_static_mcp_tool_dict(entry: Any) -> bool:
        """Returns True if entry is a legacy inline static MCP tool dict rather than a server config."""
        return (
            isinstance(entry, dict)
            and "name" in entry
            and "parameters" in entry
            and ("endpoint_url" in entry or "url" in entry)
            and "command" not in entry
            and entry.get("transport") not in ("sse", "http", "streamable_http", "streamable-http")
        )

    @staticmethod
    def _describe_mcp_server(entry: Any) -> str:
        """Returns a safe, secret-free identifier for an MCP server entry for logs and errors."""
        if isinstance(entry, dict):
            target = entry.get("url") or entry.get("http_url") or entry.get("sse_url") or entry.get("command")
            name = entry.get("name")
            if name and target:
                return f"{name} ({target})"
            return str(name or target or "mcp_server")
        name = getattr(entry, "name", None)
        target = getattr(entry, "url", None) or getattr(entry, "command", None)
        if name and target:
            return f"{name} ({target})"
        return str(name or target or "mcp_server")

    def _mount_provided_mcp_servers(self, mcp_servers: List[Any]) -> None:
        """Mounts pre-configured static MCP tools to the agent's tool registry."""
        for s in mcp_servers:
            if isinstance(s, MCPTool):
                self.tool_registry.register_tool(s)
            elif self._is_static_mcp_tool_dict(s):
                s_name = s.get("name", "mcp_service")
                s_url = s.get("http_url") or s.get("url") or s.get("endpoint_url")
                s_desc = s.get("description", f"MCP Tool from {s_name}")
                s_params = s.get("parameters", {})
                tool = create_mcp_tool(
                    name=s_name,
                    description=s_desc,
                    parameters=s_params,
                    endpoint_url=s_url,
                )
                self.tool_registry.register_tool(tool)

    async def initialize_mcp_servers(self) -> None:
        """Connects to configured external MCP servers, dynamically discovers tools, and mounts them."""
        if self._mcp_initialized or not self.mcp_servers:
            return

        if self._mcp_init_lock is None:
            self._mcp_init_lock = asyncio.Lock()

        async with self._mcp_init_lock:
            if self._mcp_initialized:
                return

            for s in self.mcp_servers:
                # If already registered as static tool, skip client connection
                if isinstance(s, MCPTool) or self._is_static_mcp_tool_dict(s):
                    continue

                server_label = self._describe_mcp_server(s)
                try:
                    if isinstance(s, BaseMCPClient):
                        client = s
                        if client.is_connected is not True:
                            await client.connect()
                    else:
                        client = create_mcp_client(s)
                        await client.connect()
                    discovered_tools = await client.get_tools()
                    for t in discovered_tools:
                        self.tool_registry.register_tool(t)
                    self._mcp_clients.append(client)
                    adk_logger.info(
                        "Mounted %d dynamic MCP tools from server (%s)",
                        len(discovered_tools),
                        server_label,
                    )
                except Exception as exc:
                    adk_logger.error("Failed to initialize MCP server '%s': %s", server_label, exc)
                    raise RuntimeError(f"Failed to initialize MCP server '{server_label}': {exc}") from exc

            self._mcp_initialized = True

    async def close_mcp_servers(self) -> None:
        """Closes all active MCP client sessions and releases background resources."""
        for client in self._mcp_clients:
            try:
                await client.close()
            except Exception as e:
                adk_logger.warning("Error disconnecting MCP client: %s", e)
        self._mcp_clients.clear()
        self._mcp_initialized = False
    def mount_mcp_tool(self, tool: Any) -> None:
        """Mounts an MCP Tool directly to this Agent's tool registry."""
        self.tool_registry.register_tool(tool)


    @classmethod
    def from_litellm_config(
        cls,
        config_path_or_dict: Union[str, Dict[str, Any]],
        agent_name: str = "LiteLLMAgent",
        **override_kwargs: Any,
    ) -> "Agent":
        """Instantiates an Agent directly configured from LiteLLM proxy_server_config.yaml or config.yaml."""
        cfg = AgentConfig.from_litellm_config(config_path_or_dict, agent_name=agent_name, **override_kwargs)
        return cls(config=cfg)

    @property
    def cost_usd(self) -> float:
        """Cumulative execution cost in USD for this agent across runs."""
        return self.total_cost_usd

    @property
    def total_tokens(self) -> int:
        """Cumulative token usage for this agent across runs."""
        return self.total_tokens_used

    @property
    def tools(self) -> List[Dict[str, Any]]:
        """Returns OpenAPI definitions of all tools available to this agent."""
        return self.tool_registry.get_tool_definitions()

    @property
    def working_memory(self) -> Any:
        """Deprecated compatibility property. WorkingMemory is replaced by the native message execution scratchpad."""
        from ..memory.working import WorkingMemory
        if not hasattr(self, "_deprecated_working_memory"):
            self._deprecated_working_memory = WorkingMemory()
        return self._deprecated_working_memory

    @property
    def model_name(self) -> str:
        return self.model.model_name

    # Compatibility property for tests checking agent.model
    @property
    def model_property(self) -> str:
        return self.model.model_name

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")
        from unittest.mock import Mock
        if hasattr(self, "model") and not isinstance(self.model, Mock) and hasattr(self.model, "config") and hasattr(self.model.config, name):
            return getattr(self.model.config, name)
        raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")

    def on(self, event_type: str, handler: Callable[[Event], Any]) -> None:
        """Subscribes an event handler to agent execution events."""
        self.event_bus.subscribe(event_type, handler)

    def create_session(
        self,
        user_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Session:
        """Generates a new session with an isolated identifier."""
        return Session(user_id=user_id, app_name=self.name, metadata=dict(metadata) if metadata else {})

    def save_session(self, session: Union[str, Session]) -> None:
        """Saves session metadata into the conversation memory backend."""
        if isinstance(session, str):
            session = Session(id=session)
        if hasattr(self.conversation_memory, "backend") and hasattr(self.conversation_memory.backend, "save_session_metadata"):
            import asyncio
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    asyncio.create_task(self.conversation_memory.backend.save_session_metadata(session.id, session.model_dump()))
                else:
                    loop.run_until_complete(self.conversation_memory.backend.save_session_metadata(session.id, session.model_dump()))
            except Exception as e:
                adk_logger.warning(f"Failed to save session metadata: {e}")

    def approve(self, request_id: str, reviewer: str = "human", reason: Optional[str] = None) -> None:
        """Convenience method to approve a pending HITL request."""
        if hasattr(self.human_in_the_loop, "submit_decision"):
            from ..human.approval import ApprovalStatus
            self.human_in_the_loop.submit_decision(request_id, ApprovalStatus.APPROVED, reviewer=reviewer, reason=reason)

    def reject(self, request_id: str, reviewer: str = "human", reason: Optional[str] = None) -> None:
        """Convenience method to reject a pending HITL request."""
        if hasattr(self.human_in_the_loop, "submit_decision"):
            from ..human.approval import ApprovalStatus
            self.human_in_the_loop.submit_decision(request_id, ApprovalStatus.REJECTED, reviewer=reviewer, reason=reason)

    def modify(self, request_id: str, modified_args: Dict[str, Any], reviewer: str = "human", reason: Optional[str] = None) -> None:
        """Convenience method to modify args and approve a pending HITL request."""
        if hasattr(self.human_in_the_loop, "submit_decision"):
            from ..human.approval import ApprovalStatus
            self.human_in_the_loop.submit_decision(request_id, ApprovalStatus.MODIFIED, reviewer=reviewer, reason=reason, modified_args=modified_args)

    async def _process_images_async(self, images: List[str]) -> List[str]:
        """Asynchronously processes raw image inputs into optimized base64 data URLs."""
        if not images:
            return []
        try:
            from ..utils.vision import VisionOptimizer
            tasks = [VisionOptimizer.process_image(img, cache=getattr(self, "vision_cache", None)) for img in images]
            return await asyncio.gather(*tasks)
        except Exception as e:
            adk_logger.warning(f"Image optimization note: {e}. Falling back to original image sources.")
            return images

    @property
    def approval_manager(self) -> Any:
        """Alias returning the HumanInTheLoop / ApprovalManager instance."""
        return self.human_in_the_loop

    def _should_require_approval(self, name: str, args: Dict[str, Any]) -> bool:
        """Determines if a tool call requires human approval."""
        if hasattr(self, "_custom_should_require_approval"):
            return self._custom_should_require_approval(name, args)
        if getattr(self, "policy_engine", None):
            pe = self.policy_engine
            if hasattr(pe, "evaluate"):
                res = pe.evaluate(name, args)
                return getattr(res, "requires_approval", False)
            if hasattr(pe, "check_approval_required"):
                return pe.check_approval_required(name, args)
        return False

    def _resolve_runtime_tools(self, runtime_tools: Optional[List[Any]]) -> Optional[List[Dict[str, Any]]]:
        """Resolves ad-hoc runtime tool definitions."""
        if not runtime_tools:
            return self.tools or None
        temp_registry = ToolRegistry()
        for t in self.tool_registry.list_tools():
            temp_registry.register_tool(t)
        for item in runtime_tools:
            if isinstance(item, Tool):
                temp_registry.register_tool(item)
            elif callable(item):
                temp_registry.register(item)
            elif isinstance(item, dict):
                fn = item.get("function", item)
                t_name = fn.get("name", "custom_tool")
                t_desc = fn.get("description", "")
                t_params = fn.get("parameters", {})
                dummy_tool = Tool(
                    func=lambda **kw: "Tool executed",
                    name=t_name,
                    description=t_desc,
                    parameters=t_params,
                )
                temp_registry.register_tool(dummy_tool)
        return temp_registry.get_tool_definitions()

    async def _prepare_run_tools(
        self,
        runtime_tools: Optional[List[Any]],
        actual_user_id: Optional[str],
        target_session: Any,
    ) -> tuple[Optional[List[Dict[str, Any]]], ToolExecutor]:
        """Builds run-scoped tool definitions and an isolated ToolExecutor when per-user or ad-hoc tools exist."""
        if self.episodic_memory is not None and not any(
            tool.name == "recall_past_episodes" for tool in self.tool_registry.list_tools()
        ):
            from ..memory.episodic import RecallEpisodicMemoryTool
            self.tool_registry.register_tool(RecallEpisodicMemoryTool(self.episodic_memory, self.name))

        if self.connected_apps is None and not runtime_tools:
            return (self.tools or None), self.tool_executor

        run_registry = ToolRegistry()
        for existing_tool in self.tool_registry.list_tools():
            run_registry.register_tool(existing_tool)

        if self.connected_apps is not None:
            resolved_tenant = self.tenant_id
            if isinstance(target_session, Session):
                resolved_tenant = target_session.metadata.get("tenant_id") or resolved_tenant
            user_app_tools = await self.connected_apps.get_user_tools(
                user_id=actual_user_id,
                app_ids=self.connected_app_ids,
                tenant_id=resolved_tenant or "default",
                unconnected_policy=self.unconnected_app_policy,
            )
            for app_tool in user_app_tools:
                run_registry.register_tool(app_tool)

        if runtime_tools:
            for item in runtime_tools:
                if isinstance(item, Tool):
                    run_registry.register_tool(item)
                elif callable(item):
                    run_registry.register(item)
                elif isinstance(item, dict):
                    fn = item.get("function", item)
                    t_name = fn.get("name", "custom_tool")
                    t_desc = fn.get("description", "")
                    t_params = fn.get("parameters", {})
                    dummy_tool = Tool(
                        func=lambda **kw: "Tool executed",
                        name=t_name,
                        description=t_desc,
                        parameters=t_params,
                    )
                    run_registry.register_tool(dummy_tool)

        run_executor = ToolExecutor(
            registry=run_registry,
            allowed_permissions=self.tool_executor.allowed_permissions,
            default_timeout=self.tool_executor.default_timeout,
            default_error_policy=self.tool_executor.default_error_policy,
        )
        tool_defs = run_registry.get_tool_definitions() or None
        return tool_defs, run_executor

    async def run(
        self,
        prompt: Union[str, List[Dict[str, Any]]],
        session: Optional[Union[str, Session]] = None,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        response_model: Optional[Type[BaseModel]] = None,
        images: Optional[List[str]] = None,
        tools: Optional[List[Any]] = None,
        **kwargs: Any,
    ) -> AgentResult:
        """Asynchronously executes the agent reasoning loop to completion."""
        target_session = session or session_id or kwargs.pop("session_id", None)
        actual_session_id = target_session.id if isinstance(target_session, Session) else (target_session or str(uuid.uuid4()))
        
        from ..session.session import current_user_id, current_session_id
        resolved_user_id = user_id or kwargs.pop("user_id", None)
        actual_user_id = (
            target_session.user_id
            if isinstance(target_session, Session) and target_session.user_id
            else (resolved_user_id or current_user_id.get())
        )

        user_token = current_user_id.set(actual_user_id)
        session_token = current_session_id.set(actual_session_id)

        try:
            # Reset turn-level chunk deduplication on retrieval tools
            for tool_obj in self.tool_registry.list_tools():
                if hasattr(tool_obj, "reset_cache"):
                    try:
                        tool_obj.reset_cache()
                    except Exception:
                        pass

            # Ensure configured MCP servers are dynamically initialized before reasoning loop
            if self.mcp_servers and not self._mcp_initialized:
                await self.initialize_mcp_servers()

            # Optimize/process images if present
            processed_images = None
            if images:
                processed_images = await self._process_images_async(images)

            # Get existing conversation turns early so retrieval strategies can resolve coreferences
            history = await self.conversation_memory.get_messages(actual_session_id)

            # Retrieve RAG context if retriever configured and mode allows pipeline
            retrieved_docs = None
            if self.retriever and isinstance(prompt, str) and self.retrieval_mode in ("pipeline", "both"):
                retrieved_docs = await self.retriever.retrieve_context(prompt, history=history)

            # Retrieve long-term cognitive memory based on the configured retrieval mode.
            retrieval_mode = getattr(self.context_manager.policy, "memory_retrieval_mode", "static")
            mem_query = prompt if isinstance(prompt, str) else str(prompt)
            if history and isinstance(prompt, str):
                from ..memory.query_rewriter import ContextualQueryRewriter
                if ContextualQueryRewriter.is_anaphoric_or_brief(prompt):
                    mem_query = await ContextualQueryRewriter.rewrite_query(
                        current_query=prompt,
                        conversation_history=history,
                        model=getattr(self, "model", None),
                    )

            memories: List[str] = []
            memory_retriever_fn = None

            if retrieval_mode == "static":
                # Keep profile facts in the memory block. Episodic recall uses a
                # dedicated tool when the episodic service is configured.
                if self.episodic_memory is not None and hasattr(self.long_term_memory, "get_profile"):
                    profile = await self.long_term_memory.get_profile(actual_user_id, query=mem_query)
                    memories = [f"{key}: {value}" for key, value in profile.items()]
                elif hasattr(self.long_term_memory, "retrieve_user_context"):
                    memories = await self.long_term_memory.retrieve_user_context(
                        user_id=actual_user_id, query=mem_query
                    )
                else:
                    memories = await self.long_term_memory.retrieve_relevant_facts(mem_query)

            elif retrieval_mode in ("dynamic", "per_iteration"):
                # Only always_include_keys (pinned) attributes go into the system prompt.
                # Episodic context is NOT pre-fetched into the static snapshot.
                if hasattr(self.long_term_memory, "get_pinned_profile"):
                    pinned = await self.long_term_memory.get_pinned_profile(user_id=actual_user_id)
                else:
                    pinned = {}
                memories = [f"{k}: {v}" for k, v in pinned.items()]

                if retrieval_mode == "dynamic":
                    # Auto-register RecallMemoryTool for this turn so the model can pull
                    # episodic context on-demand without it leaking into the system prompt.
                    if self.episodic_memory is None:
                        from ..memory.tools import RecallMemoryTool
                        recall_tool_name = "recall_memory"
                        existing_names = {t.name for t in self.tool_registry.list_tools()}
                        if recall_tool_name not in existing_names:
                            recall_tool = RecallMemoryTool(memory=self.long_term_memory)
                            self.tool_registry.register_tool(recall_tool)

                elif retrieval_mode == "per_iteration":
                    # Build the async retriever callable that the loop will call each iteration
                    async def _episodic_retriever(query: str) -> List[str]:
                        if self.episodic_memory is None and hasattr(self.long_term_memory, "search_episodic_memory"):
                            # The user query is constant for this run. Reuse the
                            # contextual rewrite computed before entering the loop.
                            search_q = mem_query if isinstance(prompt, str) and query == prompt else query
                            results = await self.long_term_memory.search_episodic_memory(
                                user_id=actual_user_id,
                                query=search_q,
                                limit=5,
                            )
                            memory_items = [
                                str(r) if str(r).strip().casefold().startswith("past context:")
                                else f"Past Context: {r}" for r in results
                            ]
                        else:
                            memory_items = []
                        return memory_items

                    memory_retriever_fn = _episodic_retriever

            else:
                # Unknown mode: fall back to static for safety
                if self.episodic_memory is not None and hasattr(self.long_term_memory, "get_profile"):
                    profile = await self.long_term_memory.get_profile(actual_user_id, query=mem_query)
                    memories = [f"{key}: {value}" for key, value in profile.items()]
                elif hasattr(self.long_term_memory, "retrieve_user_context"):
                    memories = await self.long_term_memory.retrieve_user_context(
                        user_id=actual_user_id, query=mem_query
                    )

            # Collect tools (isolated per-run registry when connected_apps or runtime tools are used)
            tool_defs, run_tool_executor = await self._prepare_run_tools(
                tools, actual_user_id, target_session
            )
            resp_model = response_model or self.response_model

            trace_id = str(uuid.uuid4())
            try:
                result = await self.loop.run(
                    prompt=prompt,
                    session_id=actual_session_id,
                    system_prompt=self.system_prompt,
                    conversation_history=history,
                    images=processed_images,
                    developer_prompt=self.developer_prompt,
                    long_term_memories=memories,
                    retrieved_documents=retrieved_docs,
                    response_model=resp_model,
                    tools=tool_defs,
                    agent_name=self.name,
                    memory_retriever=memory_retriever_fn,
                    memory_retrieval_mode=retrieval_mode,
                    run_id=trace_id,
                    tool_executor=run_tool_executor,
                )
                trace_id = result.run_id or trace_id
            except Exception as exc:
                if self.episodic_memory is not None:
                    try:
                        captured = await self.episodic_memory.capture_run(
                            trace_id=trace_id, user_id=str(actual_user_id or "__anonymous__"),
                            agent_id=self.name, session_id=actual_session_id,
                            prompt=prompt if isinstance(prompt, str) else str(prompt), error=str(exc),
                        )
                        if captured:
                            self.episodic_memory.start_worker()
                    except Exception as capture_exc:
                        adk_logger.warning("Could not capture failed episodic trace: %s", capture_exc)
                raise

            if self.episodic_memory is not None:
                try:
                    captured = await self.episodic_memory.capture_run(
                        trace_id=trace_id, user_id=str(actual_user_id or "__anonymous__"),
                        agent_id=self.name, session_id=actual_session_id,
                        prompt=prompt if isinstance(prompt, str) else str(prompt), result=result,
                    )
                    if captured:
                        self.episodic_memory.start_worker()
                except Exception as exc:
                    adk_logger.warning("Could not capture episodic trace: %s", exc)

            # Sync back updated messages to conversation memory atomically
            if hasattr(self.conversation_memory, "replace_messages"):
                await self.conversation_memory.replace_messages(actual_session_id, history)
            elif hasattr(self.conversation_memory.backend, "replace_messages"):
                await self.conversation_memory.backend.replace_messages(actual_session_id, history)
            else:
                await self.conversation_memory.backend.clear(actual_session_id)
                await self.conversation_memory.backend.add_messages(actual_session_id, history)

            # Post-turn automated memory extraction if enabled in policy
            mem_policy = getattr(self.long_term_memory, "episodic_policy", None)
            if self.episodic_memory is None and mem_policy and getattr(mem_policy, "automatic_memory_extraction", False):
                from ..memory.extractor import MemoryExtractor
                extractor = MemoryExtractor(memory=self.long_term_memory, model=getattr(self, "model", None))
                prompt_text = prompt if isinstance(prompt, str) else str(prompt)
                asst_resp = getattr(result, "content", None)
                asyncio.create_task(
                    extractor.extract_from_turn(
                        user_id=actual_user_id,
                        user_prompt=prompt_text,
                        assistant_response=asst_resp,
                    )
                )

            # Update cumulative spend and token tracking
            self.total_cost_usd += getattr(result, "cost_usd", 0.0)
            self.total_tokens_used += getattr(result, "total_tokens", 0)

            return result
        finally:
            current_user_id.reset(user_token)
            current_session_id.reset(session_token)

    def run_sync(
        self,
        prompt: Union[str, List[Dict[str, Any]]],
        session: Optional[Union[str, Session]] = None,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        response_model: Optional[Type[BaseModel]] = None,
        images: Optional[List[str]] = None,
        tools: Optional[List[Any]] = None,
        **kwargs: Any,
    ) -> AgentResult:
        """Synchronously executes the agent reasoning loop."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop is not None and loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(
                    lambda: asyncio.run(
                        self.run(
                            prompt,
                            session=session,
                            session_id=session_id,
                            user_id=user_id,
                            response_model=response_model,
                            images=images,
                            tools=tools,
                            **kwargs,
                        )
                    )
                )
                return future.result()
        else:
            return asyncio.run(
                self.run(
                    prompt,
                    session=session,
                    session_id=session_id,
                    user_id=user_id,
                    response_model=response_model,
                    images=images,
                    tools=tools,
                    **kwargs,
                )
            )

    # Backward compatibility aliases
    def invoke(
        self,
        prompt: Union[str, List[Dict[str, Any]]],
        session: Optional[Union[str, Session]] = None,
        session_id: Optional[str] = None,
        images: Optional[List[str]] = None,
        response_model: Optional[Type[BaseModel]] = None,
        tools: Optional[List[Any]] = None,
        **kwargs: Any,
    ) -> AgentResult:
        """Backward compatible invocation method executing the agent reasoning loop synchronously."""
        return self.run_sync(
            prompt,
            session=session,
            session_id=session_id,
            response_model=response_model,
            images=images,
            tools=tools,
            **kwargs,
        )

    async def ainvoke(
        self,
        prompt: Union[str, List[Dict[str, Any]]],
        session: Optional[Union[str, Session]] = None,
        session_id: Optional[str] = None,
        images: Optional[List[str]] = None,
        response_model: Optional[Type[BaseModel]] = None,
        tools: Optional[List[Any]] = None,
        **kwargs: Any,
    ) -> AgentResult:
        """Backward compatible async invocation method."""
        return await self.run(
            prompt,
            session=session,
            session_id=session_id,
            response_model=response_model,
            images=images,
            tools=tools,
            **kwargs,
        )

    def stream(
        self,
        prompt: Union[str, List[Dict[str, Any]]],
        session: Optional[Union[str, Session]] = None,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        images: Optional[List[str]] = None,
        response_model: Optional[Type[BaseModel]] = None,
        tools: Optional[List[Any]] = None,
        stream_events: bool = False,
        **kwargs: Any,
    ) -> AgentStream:
        """Streams live events emitted during agent execution. Supports both async for and sync for."""
        target_session = session or session_id or kwargs.pop("session_id", None)
        actual_session_id = target_session.id if isinstance(target_session, Session) else (target_session or str(uuid.uuid4()))
        
        from ..session.session import current_user_id, current_session_id
        resolved_user_id = user_id or kwargs.pop("user_id", None)
        actual_user_id = (
            target_session.user_id
            if isinstance(target_session, Session) and target_session.user_id
            else (resolved_user_id or current_user_id.get())
        )

        async def _generator() -> AsyncIterator[Union[Event, Dict[str, Any]]]:
            user_token = current_user_id.set(actual_user_id)
            session_token = current_session_id.set(actual_session_id)

            # Reset turn-level chunk deduplication on retrieval tools
            for tool_obj in self.tool_registry.list_tools():
                if hasattr(tool_obj, "reset_cache"):
                    try:
                        tool_obj.reset_cache()
                    except Exception:
                        pass

            # Ensure configured MCP servers are dynamically initialized before streaming
            if self.mcp_servers and not self._mcp_initialized:
                await self.initialize_mcp_servers()

            processed_images = None
            if images:
                processed_images = await self._process_images_async(images)

            history = await self.conversation_memory.get_messages(actual_session_id)

            retrieved_docs = None
            if self.retriever and isinstance(prompt, str) and self.retrieval_mode in ("pipeline", "both"):
                retrieved_docs = await self.retriever.retrieve_context(prompt, history=history)

            retrieval_mode = getattr(self.context_manager.policy, "memory_retrieval_mode", "static")
            mem_query = prompt if isinstance(prompt, str) else str(prompt)
            if history and isinstance(prompt, str):
                from ..memory.query_rewriter import ContextualQueryRewriter
                if ContextualQueryRewriter.is_anaphoric_or_brief(prompt):
                    mem_query = await ContextualQueryRewriter.rewrite_query(
                        current_query=prompt,
                        conversation_history=history,
                        model=getattr(self, "model", None),
                    )

            memory_retriever_fn = None
            if retrieval_mode == "static":
                if self.episodic_memory is not None and hasattr(self.long_term_memory, "get_profile"):
                    profile = await self.long_term_memory.get_profile(actual_user_id, query=mem_query)
                    memories = [f"{key}: {value}" for key, value in profile.items()]
                elif hasattr(self.long_term_memory, "retrieve_user_context"):
                    memories = await self.long_term_memory.retrieve_user_context(
                        user_id=actual_user_id, query=mem_query
                    )
                else:
                    memories = await self.long_term_memory.retrieve_relevant_facts(mem_query)
            elif retrieval_mode in ("dynamic", "per_iteration"):
                if hasattr(self.long_term_memory, "get_pinned_profile"):
                    pinned = await self.long_term_memory.get_pinned_profile(user_id=actual_user_id)
                else:
                    pinned = {}
                memories = [f"{k}: {v}" for k, v in pinned.items()]

                if retrieval_mode == "dynamic":
                    if self.episodic_memory is None:
                        from ..memory.tools import RecallMemoryTool
                        if not any(t.name == "recall_memory" for t in self.tool_registry.list_tools()):
                            self.tool_registry.register_tool(RecallMemoryTool(memory=self.long_term_memory))
                else:
                    async def _episodic_retriever(query: str) -> List[str]:
                        if self.episodic_memory is not None or not hasattr(self.long_term_memory, "search_episodic_memory"):
                            return []
                        search_q = mem_query if isinstance(prompt, str) and query == prompt else query
                        results = await self.long_term_memory.search_episodic_memory(
                            user_id=actual_user_id, query=search_q, limit=5
                        )
                        return [
                            str(r) if str(r).strip().casefold().startswith("past context:")
                            else f"Past Context: {r}" for r in results
                        ]

                    memory_retriever_fn = _episodic_retriever
            else:
                if self.episodic_memory is not None and hasattr(self.long_term_memory, "get_profile"):
                    profile = await self.long_term_memory.get_profile(actual_user_id, query=mem_query)
                    memories = [f"{key}: {value}" for key, value in profile.items()]
                elif hasattr(self.long_term_memory, "retrieve_user_context"):
                    memories = await self.long_term_memory.retrieve_user_context(
                        user_id=actual_user_id, query=mem_query
                    )
                else:
                    memories = await self.long_term_memory.retrieve_relevant_facts(mem_query)

            tool_defs, run_tool_executor = await self._prepare_run_tools(
                tools, actual_user_id, target_session
            )
            resp_model = response_model or self.response_model

            stream_trace_id: Optional[str] = None
            stream_output = ""
            stream_error: Optional[str] = None
            stream_tool_calls: List[Dict[str, Any]] = []
            stream_tool_args: Dict[str, Dict[str, Any]] = {}

            try:
                async for event in self.loop.stream(
                    prompt=prompt,
                    session_id=actual_session_id,
                    system_prompt=self.system_prompt,
                    conversation_history=history,
                    images=processed_images,
                    developer_prompt=self.developer_prompt,
                    long_term_memories=memories,
                    retrieved_documents=retrieved_docs,
                    response_model=resp_model,
                    tools=tool_defs,
                    agent_name=self.name,
                    memory_retriever=memory_retriever_fn,
                    memory_retrieval_mode=retrieval_mode,
                    tool_executor=run_tool_executor,
                ):
                    if isinstance(event, AgentStarted):
                        stream_trace_id = event.run_id
                    elif isinstance(event, AgentFinished):
                        stream_trace_id = event.run_id or stream_trace_id
                        stream_output = event.output
                    elif isinstance(event, AgentErrorEvent):
                        stream_trace_id = event.run_id or stream_trace_id
                        stream_error = event.error
                    elif isinstance(event, ToolCallStarted):
                        stream_tool_args[event.tool_call_id] = event.arguments
                    elif isinstance(event, ToolCallCompleted):
                        stream_tool_calls.append({"name": event.tool_name,
                            "arguments": stream_tool_args.get(event.tool_call_id, {}), "result": event.result})
                    elif isinstance(event, ToolCallFailed):
                        stream_tool_calls.append({"name": event.tool_name,
                            "arguments": stream_tool_args.get(event.tool_call_id, {}), "error": event.error})
                    if stream_events:
                        if isinstance(event, TextDelta):
                            yield {"type": "content", "delta": event.delta}
                        elif isinstance(event, ToolCallStarted):
                            yield {"type": "tool_start", "name": event.tool_name, "arguments": event.arguments}
                        elif isinstance(event, ToolCallCompleted):
                            yield {"type": "tool_end", "name": event.tool_name, "result": event.result}
                        elif isinstance(event, HumanApprovalRequired):
                            yield {
                                "type": "requires_approval",
                                "pending_approvals": [
                                    {
                                        "id": event.tool_call_id,
                                        "tool_name": event.tool_name,
                                        "original_args": event.arguments,
                                    }
                                ],
                                "session_id": actual_session_id,
                            }
                        elif isinstance(event, dict):
                            yield event
                        else:
                            yield {"type": event.type, **getattr(event, "data", {})}
                    else:
                        yield event
                if self.episodic_memory is not None and stream_trace_id:
                    from types import SimpleNamespace
                    try:
                        captured = await self.episodic_memory.capture_run(
                            trace_id=stream_trace_id, user_id=str(actual_user_id or "__anonymous__"),
                            agent_id=self.name, session_id=actual_session_id,
                            prompt=prompt if isinstance(prompt, str) else str(prompt),
                            result=SimpleNamespace(text=stream_output, tool_calls=stream_tool_calls, status="completed")
                            if stream_error is None else None,
                            error=stream_error,
                        )
                        if captured:
                            self.episodic_memory.start_worker()
                    except Exception as exc:
                        adk_logger.warning("Could not capture streamed episodic trace: %s", exc)
            finally:
                try:
                    if hasattr(self.conversation_memory, "replace_messages"):
                        await self.conversation_memory.replace_messages(actual_session_id, history)
                    elif hasattr(self.conversation_memory.backend, "replace_messages"):
                        await self.conversation_memory.backend.replace_messages(actual_session_id, history)
                    else:
                        await self.conversation_memory.backend.clear(actual_session_id)
                        await self.conversation_memory.backend.add_messages(actual_session_id, history)
                except Exception:
                    pass
                current_user_id.reset(user_token)
                current_session_id.reset(session_token)

        return AgentStream(_generator)

    def astream(
        self,
        prompt: Union[str, List[Dict[str, Any]]],
        session: Optional[Union[str, Session]] = None,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        images: Optional[List[str]] = None,
        response_model: Optional[Type[BaseModel]] = None,
        tools: Optional[List[Any]] = None,
        stream_events: bool = False,
        **kwargs: Any,
    ) -> AgentStream:
        """Asynchronously streams output tokens or events. Supports both async for and sync for."""
        target_session = session or session_id or kwargs.pop("session_id", None)
        actual_session_id = target_session.id if isinstance(target_session, Session) else (target_session or str(uuid.uuid4()))

        async def _generator() -> AsyncIterator[Union[str, Dict[str, Any], Event]]:
            base_stream = self.stream(
                prompt=prompt,
                session=target_session,
                session_id=actual_session_id,
                user_id=user_id,
                images=images,
                response_model=response_model,
                tools=tools,
                stream_events=stream_events,
                **kwargs,
            )
            async for item in base_stream:
                if stream_events:
                    yield item
                else:
                    if isinstance(item, TextDelta):
                        yield item.delta
                    elif isinstance(item, str):
                        yield item
                    elif hasattr(item, "delta"):
                        yield getattr(item, "delta")
                    elif isinstance(item, dict) and "delta" in item:
                        yield item["delta"]

        return AgentStream(_generator)

    async def _aget_completion(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> Any:
        """Internal helper for backward compatibility with completion mocks."""
        import litellm
        from ..security import PIIScrubber

        clean_messages = []
        for msg in messages:
            cleaned = {k: v for k, v in msg.items() if k != "token_count"}
            clean_messages.append(cleaned)

        if getattr(self, "scrub_pii", False):
            clean_messages = PIIScrubber.scrub_messages(clean_messages)

        call_kwargs: Dict[str, Any] = {
            "model": str(self.model),
            "messages": clean_messages,
        }
        if tools:
            call_kwargs["tools"] = tools
        call_kwargs.update(kwargs)
        return await litellm.acompletion(**call_kwargs)

    @classmethod
    def from_config(cls, config: AgentConfig, **kwargs: Any) -> "Agent":
        """Instantiates an Agent from an AgentConfig model."""
        return cls(config=config, **kwargs)

    @classmethod
    def from_yaml(cls, yaml_content_or_path: str, **kwargs: Any) -> "Agent":
        """Instantiates an Agent from a YAML string or file path."""
        cfg = AgentConfig.from_yaml(yaml_content_or_path)
        return cls(config=cfg, **kwargs)

    async def consolidate_memory(self, user_id: Optional[str] = None, archive_stale_days: float = 30.0) -> Dict[str, Any]:
        """Consolidates long-term memory for a user, deduplicating profile attributes
        and archiving low-utility, stale episodic memories."""
        if not self.long_term_memory:
            return {"status": "skipped", "reason": "no_long_term_memory"}
        from ..memory.consolidator import MemoryConsolidator
        from ..session.session import current_user_id
        uid = str(user_id or current_user_id.get() or "__global__")
        consolidator = MemoryConsolidator(self.long_term_memory)
        return await consolidator.consolidate_memories(uid, archive_stale_days=archive_stale_days)

    async def aclose(self) -> None:
        """Closes model client connections, MCP servers, and memory resources."""
        await self.close_mcp_servers()
        if self.episodic_memory is not None:
            await self.episodic_memory.close()
        await self.model.aclose()
        if hasattr(self.conversation_memory, "close"):
            await self.conversation_memory.close()

    async def __aenter__(self) -> "Agent":
        if self.mcp_servers and not self._mcp_initialized:
            await self.initialize_mcp_servers()
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        await self.aclose()



# Backward compatibility subclass/alias
LiteLLMAgent = Agent
