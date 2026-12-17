"""Tests for the typed `_meta` conventions."""

from aclientp.schema import field_meta


def test_not_required_keys_are_optional_at_runtime() -> None:
    assert field_meta.TerminalInfoMeta.__required_keys__ == {"terminal_id"}
    assert field_meta.TerminalInfoMeta.__optional_keys__ == {"cwd"}
    assert field_meta.TerminalAuthValue.__optional_keys__ == {"args", "env"}
    assert field_meta.SubagentSessionInfoMeta.__optional_keys__ == {"message_end_index"}
    assert field_meta.AntigravityAutoReview.__required_keys__ == {"decision", "mode"}
    assert field_meta.AntigravityAutoReview.__optional_keys__ == {"trigger"}
    assert field_meta.AntigravityAutoReviewTrigger.__required_keys__ == {"type"}
    assert field_meta.AntigravityAutoReviewTrigger.__optional_keys__ == {"detail"}
    assert field_meta.AntigravityCapabilitiesMeta.__required_keys__ == {
        "tier",
        "autoReview",
        "turnUsage",
    }
    assert field_meta.AntigravityCapabilitiesMeta.__optional_keys__ == {"systemPrompt"}
    assert field_meta.SessionReadSupport.__required_keys__ == {"supported"}
    assert field_meta.SessionReadSupport.__optional_keys__ == {"subagents", "filters"}
    assert field_meta.GatewayConfig.__required_keys__ == {"baseUrl", "headers"}
    assert field_meta.GatewayConfig.__optional_keys__ == {"providerName"}
    assert field_meta.TokenCount.__optional_keys__ == {
        "cachedWriteTokens",
        "cacheWriteInputTokens",
    }
    assert field_meta.ClaudeCodeAuthAccountMeta.__required_keys__ == {"kind"}
    assert field_meta.ClaudeCodeAuthAccountMeta.__optional_keys__ == {"detail", "plan"}
    assert field_meta.SubagentStatusEntry.__required_keys__ == {"sessionId", "state"}
    assert "parentSessionId" in field_meta.SubagentStatusEntry.__optional_keys__


def test_wire_keys_that_are_not_identifiers() -> None:
    assert "terminal-auth" in field_meta.ClientCapabilitiesMeta.__optional_keys__
    assert "subagent-transcript" in field_meta.ClientCapabilitiesMeta.__optional_keys__
    assert "parameterizedModelPicker" in field_meta.ClientCapabilitiesMeta.__optional_keys__
    assert field_meta.TerminalAuthMethodMeta.__required_keys__ == {"terminal-auth"}
    assert field_meta.ApiKeyAuthMethodMeta.__required_keys__ == {"api-key"}
    assert field_meta.ApiKeyAuthMeta.__optional_keys__ == {"api-key"}
    assert "_claude/model" in field_meta.UsageUpdateMeta.__optional_keys__
    assert "antigravity" in field_meta.UsageUpdateMeta.__optional_keys__
    assert "_claude/askUserQuestionOption" in field_meta.ElicitationEnumOptionMeta.__optional_keys__
