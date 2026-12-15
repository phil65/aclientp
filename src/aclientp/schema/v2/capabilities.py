"""v2 capabilities exchanged in ``initialize``.

Support markers are objects: ``{}`` means supported, omitted or ``null`` means not
supported. Capabilities of individual objects (tool calls, terminals, cursors,
subagent sessions) live with those objects.
"""

from pydantic import MISSING
from pydantic.alias_generators import to_snake

from aclientp.schema.lenient import DefaultOnError  # noqa: TC001
from aclientp.schema.v2.base import AnnotatedObject


def supports(capabilities: AnnotatedObject | MISSING | None, path: str) -> bool:
    """Whether a capability marker is present, by its dotted wire path.

    ``path`` uses the spec's camelCase names, e.g.
    ``supports(init.capabilities, "session.systemPrompt.mode.override")``. Every
    object on the way must be present: omitted (``MISSING``) or ``null`` at any
    level means not supported. Unknown names mean not supported.
    """
    node: object = capabilities
    for name in path.split("."):
        if node is MISSING or node is None or not isinstance(node, AnnotatedObject):
            return False
        attr = to_snake(name)
        if attr not in type(node).model_fields:
            return False
        node = getattr(node, attr)
    return node is not MISSING and node is not None


class TerminalAuthCapabilities(AnnotatedObject):
    """Capabilities for terminal authentication methods."""


class ClientAuthCapabilities(AnnotatedObject):
    """Authentication capabilities supported by the client."""

    terminal: DefaultOnError[TerminalAuthCapabilities | MISSING | None] = MISSING
    """Whether the client supports ``terminal`` authentication methods."""


class AuthStatusCapabilities(AnnotatedObject):
    """Auth status capabilities supported by the agent.

    ``{}`` means the agent supports ``auth/status`` and can send ``auth/status_update``.
    """


class AgentAuthCapabilities(AnnotatedObject):
    """Authentication-related extension capabilities supported by the agent."""

    status: DefaultOnError[AuthStatusCapabilities | MISSING | None] = MISSING
    """Whether the agent supports the ``auth/status`` method."""


class QuotaCapabilities(AnnotatedObject):
    """**UNSTABLE**: Quota capabilities supported by the agent.

    ``{}`` means the agent supports ``quota/status`` and can send ``quota/status_update``.
    """


class ElicitationFormCapabilities(AnnotatedObject):
    """Form-based elicitation capabilities."""


class ElicitationUrlCapabilities(AnnotatedObject):
    """URL-based elicitation capabilities."""


class ElicitationCapabilities(AnnotatedObject):
    """Elicitation capabilities supported by the client."""

    form: DefaultOnError[ElicitationFormCapabilities | MISSING | None] = MISSING
    """Whether the client supports form-based elicitation."""

    url: DefaultOnError[ElicitationUrlCapabilities | MISSING | None] = MISSING
    """Whether the client supports URL-based elicitation."""


class CommandsSkillCapabilities(AnnotatedObject):
    """**UNSTABLE**: Client support for ``skill`` command entries."""


class CommandsCapabilities(AnnotatedObject):
    """**UNSTABLE**: Command types the client understands in addition to ``command``."""

    skill: DefaultOnError[CommandsSkillCapabilities | MISSING | None] = MISSING
    """Support for ``skill`` command entries."""


class PromptSuggestionsImageCapabilities(AnnotatedObject):
    """**UNSTABLE**: Capabilities for image content in prompt suggestions."""


class PromptSuggestionsAudioCapabilities(AnnotatedObject):
    """**UNSTABLE**: Capabilities for audio content in prompt suggestions."""


class PromptSuggestionsEmbeddedContextCapabilities(AnnotatedObject):
    """**UNSTABLE**: Capabilities for embedded resources in prompt suggestions."""


class PromptSuggestionsCapabilities(AnnotatedObject):
    """**UNSTABLE**: Client support for ``prompt_suggestions_update`` session updates."""

    image: DefaultOnError[PromptSuggestionsImageCapabilities | MISSING | None] = MISSING
    """Whether prompt suggestions may include ``image`` content blocks."""

    audio: DefaultOnError[PromptSuggestionsAudioCapabilities | MISSING | None] = MISSING
    """Whether prompt suggestions may include ``audio`` content blocks."""

    embedded_context: DefaultOnError[
        PromptSuggestionsEmbeddedContextCapabilities | MISSING | None
    ] = MISSING
    """Whether prompt suggestions may include ``resource`` content blocks."""


class SessionRewindCapabilities(AnnotatedObject):
    """**UNSTABLE**: Client support for ``session_rewound`` session updates.

    ``{}`` means the client removes the rewound history when it receives the update.
    Agents only send ``session_rewound``, and only advertise ``rewind`` on a cursor, to
    a client that advertised it. See the
    [Session Rewind RFD](https://agentclientprotocol.com/rfds/session-rewind).
    """


class ClientSessionCapabilities(AnnotatedObject):
    """**UNSTABLE**: Session-related capabilities supported by the client."""

    prompt_suggestions: DefaultOnError[PromptSuggestionsCapabilities | MISSING | None] = MISSING
    """Support for ``prompt_suggestions_update`` session updates."""

    commands: DefaultOnError[CommandsCapabilities | MISSING | None] = MISSING
    """Command types the client understands in addition to ``command``."""

    rewind: DefaultOnError[SessionRewindCapabilities | MISSING | None] = MISSING
    """Support for ``session_rewound`` session updates."""


class ClientCapabilities(AnnotatedObject):
    """Capabilities supported by the client."""

    auth: DefaultOnError[ClientAuthCapabilities | MISSING | None] = MISSING
    """Authentication capabilities supported by the client. Determines which authentication
    method types the agent may include in its ``InitializeResponse``."""

    elicitation: DefaultOnError[ElicitationCapabilities | MISSING | None] = MISSING
    """Elicitation capabilities supported by the client. Determines which elicitation modes the
    agent may use."""

    session: DefaultOnError[ClientSessionCapabilities | MISSING | None] = MISSING
    """Session-related capabilities supported by the client."""


class PromptImageCapabilities(AnnotatedObject):
    """Capabilities for image content in prompt requests."""


class PromptAudioCapabilities(AnnotatedObject):
    """Capabilities for audio content in prompt requests."""


class PromptEmbeddedContextCapabilities(AnnotatedObject):
    """Capabilities for embedded context in prompt requests."""


class PromptSkillInlineCapabilities(AnnotatedObject):
    """**UNSTABLE**: Capabilities for ``skill`` content blocks at any position in a prompt."""


class PromptSkillCapabilities(AnnotatedObject):
    """**UNSTABLE**: Capabilities for ``skill`` content blocks in prompt requests."""

    inline: DefaultOnError[PromptSkillInlineCapabilities | MISSING | None] = MISSING
    """Agent supports ``skill`` content blocks at any position in a prompt."""


class PromptDeliverySteerCapabilities(AnnotatedObject):
    """**UNSTABLE** (upcoming upstream #1261): the agent accepts ``delivery: "steer"``."""


class PromptDeliveryQueueCapabilities(AnnotatedObject):
    """**UNSTABLE** (upcoming upstream #1261): the agent accepts ``delivery: "queue"``."""


class PromptDeliveryCapabilities(AnnotatedObject):
    """**UNSTABLE** (upcoming upstream #1261): ``delivery`` values the agent supports.

    Omitted and ``None`` mean unsupported, for the object and for each value.
    """

    steer: DefaultOnError[PromptDeliverySteerCapabilities | MISSING | None] = MISSING
    """Insert the message into the current turn at the next safe point."""

    queue: DefaultOnError[PromptDeliveryQueueCapabilities | MISSING | None] = MISSING
    """Hold the message until the turn ends, then start a new turn with it."""


class PromptCapabilities(AnnotatedObject):
    """Prompt capabilities supported by the agent in ``session/prompt`` requests."""

    image: DefaultOnError[PromptImageCapabilities | MISSING | None] = MISSING
    """Agent supports ``image`` content blocks."""

    audio: DefaultOnError[PromptAudioCapabilities | MISSING | None] = MISSING
    """Agent supports ``audio`` content blocks."""

    embedded_context: DefaultOnError[PromptEmbeddedContextCapabilities | MISSING | None] = MISSING
    """Agent supports embedded context in ``session/prompt`` requests."""

    skill: DefaultOnError[PromptSkillCapabilities | MISSING | None] = MISSING
    """Agent supports ``skill`` content blocks."""

    delivery: DefaultOnError[PromptDeliveryCapabilities | MISSING | None] = MISSING
    """**UNSTABLE** (upcoming upstream #1261): ``delivery`` values of ``session/prompt``."""


class McpStdioCapabilities(AnnotatedObject):
    """Capabilities for stdio MCP server transports."""


class McpHttpCapabilities(AnnotatedObject):
    """Capabilities for HTTP MCP server transports."""


class McpAcpCapabilities(AnnotatedObject):
    """**UNSTABLE**: Capabilities for ACP MCP server transports."""


class McpCapabilities(AnnotatedObject):
    """MCP capabilities supported by the agent for session lifecycle requests."""

    stdio: DefaultOnError[McpStdioCapabilities | MISSING | None] = MISSING
    """Agent supports ``stdio`` MCP servers."""

    http: DefaultOnError[McpHttpCapabilities | MISSING | None] = MISSING
    """Agent supports ``http`` MCP servers."""

    acp: DefaultOnError[McpAcpCapabilities | MISSING | None] = MISSING
    """Agent supports ``acp`` MCP servers."""


class SessionDeleteCapabilities(AnnotatedObject):
    """Capabilities for the ``session/delete`` method."""


class SessionAdditionalDirectoriesCapabilities(AnnotatedObject):
    """Capabilities for additional session directories support."""


class SessionSystemPromptOverrideCapabilities(AnnotatedObject):
    """Capabilities for the ``override`` system prompt mode."""


class SessionSystemPromptModeCapabilities(AnnotatedObject):
    """System prompt delivery modes the agent supports in addition to ``append``."""

    override: DefaultOnError[SessionSystemPromptOverrideCapabilities | MISSING | None] = MISSING
    """Whether the agent supports ``override`` mode."""


class SessionSystemPromptCapabilities(AnnotatedObject):
    """Capabilities for client-provided system prompts."""

    mode: DefaultOnError[SessionSystemPromptModeCapabilities | MISSING | None] = MISSING
    """Delivery modes the agent supports in addition to ``append``."""


class SessionForkCapabilities(AnnotatedObject):
    """**UNSTABLE**: Capabilities for the ``session/fork`` method."""


class SessionArchiveCapabilities(AnnotatedObject):
    """**UNSTABLE**: Capabilities for ``session/archive`` and ``session/unarchive``."""


class SessionStatusCapabilities(AnnotatedObject):
    """**UNSTABLE**: Capabilities for the ``session/status`` method."""


class SessionOptionsCapabilities(AnnotatedObject):
    """**UNSTABLE**: Capabilities for the ``session/options`` method."""


class SessionTitleCapabilities(AnnotatedObject):
    """**UNSTABLE**: Capabilities for Client-set session titles."""


class SessionCapabilities(AnnotatedObject):
    """Session capabilities supported by the agent.

    ``{}`` means the agent supports the baseline session methods: ``session/new``,
    ``session/list``, ``session/resume``, ``session/close``, ``session/prompt``,
    ``session/cancel`` and ``session/update``.
    """

    prompt: DefaultOnError[PromptCapabilities | MISSING | None] = MISSING
    """Prompt capabilities supported by the agent in ``session/prompt`` requests."""

    mcp: DefaultOnError[McpCapabilities | MISSING | None] = MISSING
    """MCP capabilities supported by the agent for session lifecycle requests."""

    delete: DefaultOnError[SessionDeleteCapabilities | MISSING | None] = MISSING
    """Whether the agent supports ``session/delete``."""

    additional_directories: DefaultOnError[
        SessionAdditionalDirectoriesCapabilities | MISSING | None
    ] = MISSING
    """Whether the agent supports ``additionalDirectories`` on supported session lifecycle
    requests."""

    system_prompt: DefaultOnError[SessionSystemPromptCapabilities | MISSING | None] = MISSING
    """Whether the agent supports ``systemPrompt`` on session lifecycle requests."""

    fork: DefaultOnError[SessionForkCapabilities | MISSING | None] = MISSING
    """Whether the agent supports ``session/fork``."""

    archive: DefaultOnError[SessionArchiveCapabilities | MISSING | None] = MISSING
    """Whether the agent supports ``session/archive`` and ``session/unarchive``."""

    status: DefaultOnError[SessionStatusCapabilities | MISSING | None] = MISSING
    """Whether the agent supports ``session/status``."""

    options: DefaultOnError[SessionOptionsCapabilities | MISSING | None] = MISSING
    """Whether the agent supports ``session/options``."""

    title: DefaultOnError[SessionTitleCapabilities | MISSING | None] = MISSING
    """Whether the agent supports ``session/set_title``."""


class ProvidersCapabilities(AnnotatedObject):
    """**UNSTABLE**: Provider configuration capabilities supported by the agent."""


class AgentCapabilities(AnnotatedObject):
    """Capabilities supported by the agent."""

    session: DefaultOnError[SessionCapabilities | MISSING | None] = MISSING
    """Session capabilities supported by the agent."""

    auth: DefaultOnError[AgentAuthCapabilities | MISSING | None] = MISSING
    """Authentication-related extension capabilities supported by the agent."""

    providers: DefaultOnError[ProvidersCapabilities | MISSING | None] = MISSING
    """Provider configuration capabilities supported by the agent."""

    quota: DefaultOnError[QuotaCapabilities | MISSING | None] = MISSING
    """**UNSTABLE**: Whether the agent supports ``quota/status`` and ``quota/status_update``."""
