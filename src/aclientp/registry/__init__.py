"""ACP Registry - fetch and query agent entries from the ACP registry."""

import aclientp._pydantic_plugin  # noqa: F401  # before any submodule builds a model
from aclientp.registry.fetch import fetch_agent, fetch_registry, list_agents
from aclientp.registry.model import (
    AgentLaunch,
    BaseDistribution,
    BinaryDistribution,
    Distribution,
    DistributionUnion,
    NpxDistribution,
    Registry,
    RegistryAgent,
    UvxDistribution,
)

__all__ = [
    "AgentLaunch",
    "BaseDistribution",
    "BinaryDistribution",
    "Distribution",
    "DistributionUnion",
    "NpxDistribution",
    "Registry",
    "RegistryAgent",
    "UvxDistribution",
    "fetch_agent",
    "fetch_registry",
    "list_agents",
]
