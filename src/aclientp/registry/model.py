"""Data models for ACP registry entries."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from functools import cached_property
import logging
from pathlib import Path
import platform
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator

from aclientp.registry.prepare import (
    DEFAULT_BIN_DIR,
    has_npx_runner,
    has_uvx_runner,
    prepare_npx,
    prepare_registry_binary,
    prepare_uvx,
)


logger = logging.getLogger(__name__)


def get_platform_key() -> str:
    """Return a ``{system}-{arch}`` (or ``linux-{arch}-musl``) key for the current platform."""
    system = platform.system().lower()
    machine = platform.machine().lower()

    match machine:
        case "x86_64" | "amd64":
            arch = "x86_64"
        case "arm64" | "aarch64":
            arch = "aarch64"
        case _:
            arch = machine

    if system == "linux" and platform.libc_ver()[0] == "musl":
        return f"{system}-{arch}-musl"
    return f"{system}-{arch}"


class BaseDistribution(BaseModel, ABC):
    """Base class for agent distribution methods."""

    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)

    @abstractmethod
    def format_cmd(self) -> str: ...

    @abstractmethod
    def format_args(self) -> tuple[str, ...]: ...


class NpxDistribution(BaseDistribution):
    """Distribution via npx / bunx."""

    package: str

    def format_cmd(self) -> str:
        return "bunx"

    def format_args(self) -> tuple[str, ...]:
        return (self.package, *self.args)


class UvxDistribution(BaseDistribution):
    """Distribution via uvx."""

    package: str

    def format_cmd(self) -> str:
        return "uvx"

    def format_args(self) -> tuple[str, ...]:
        return (self.package, *self.args)


class BinaryDistribution(BaseDistribution):
    """Distribution via a pre-built binary archive."""

    archive: str
    cmd: str

    def format_cmd(self) -> str:
        return Path(self.cmd).name

    def format_args(self) -> tuple[str, ...]:
        return (*self.args,)


Distribution = NpxDistribution | UvxDistribution | BinaryDistribution


class DistributionUnion(BaseModel):
    """Container that holds the possible distribution variants for an agent."""

    npx: NpxDistribution | None = None
    uvx: UvxDistribution | None = None
    binary: dict[str, BinaryDistribution] | None = None


class RegistryAgent(BaseModel):
    """A single agent entry in the ACP registry."""

    id: str
    name: str
    version: str
    description: str
    repository: str | None = None
    authors: list[str] = Field(default_factory=list)
    license: str | None = None
    icon: str | None = None
    distribution: DistributionUnion

    def __str__(self) -> str:
        return f"{self.name} ({self.id})"

    @cached_property
    def dist(self) -> Distribution:
        """Resolve the best distribution for the current platform."""
        dist = self.distribution
        platform_key = get_platform_key()
        binary_distro = dist.binary.get(platform_key) if dist.binary else None

        if dist.npx is not None and has_npx_runner():
            return dist.npx
        if dist.uvx is not None and has_uvx_runner():
            return dist.uvx
        if binary_distro is not None:
            return binary_distro
        if dist.npx is not None:
            return dist.npx
        if dist.uvx is not None:
            return dist.uvx
        if dist.binary is not None:
            raise ValueError(f"No binary distribution found for platform {platform_key!r}")
        raise ValueError("Unsupported distribution type.")

    async def prepare(
        self,
        extra_args: list[str] | None = None,
        *,
        bin_dir: Path = DEFAULT_BIN_DIR,
        python: str | None = None,
    ) -> list[str]:
        """Resolve this agent to a runnable command list.

        Binary agents are cached per release under *bin_dir*
        (``<bin_dir>/<id>/<version>-<archive hash>/files/<cmd>``, with the other files of
        the archive); a new registry version downloads the new release, and older ones are
        removed once they were not started for two weeks. *python* pins the interpreter of
        uvx agents (default: uv picks one that fits the package).

        The distribution's environment variables are not part of the command: use
        :meth:`prepare_launch` to get both.
        """
        args = extra_args or []
        match self.dist:
            case NpxDistribution() as dist:
                return prepare_npx(dist, args)
            case UvxDistribution() as dist:
                return prepare_uvx(dist, args, python=python)
            case BinaryDistribution() as dist:
                return await prepare_registry_binary(self.id, self.version, dist, args, bin_dir)
            case _:
                raise ValueError("Unsupported distribution type.")

    async def prepare_launch(
        self,
        extra_args: list[str] | None = None,
        *,
        bin_dir: Path = DEFAULT_BIN_DIR,
        python: str | None = None,
    ) -> AgentLaunch:
        """The command (as :meth:`prepare`) and the distribution's environment variables.

        Start the agent with ``agent_environment(launch.env)``
        (:func:`aclientp.environment.agent_environment`) to give it the user's environment
        plus these variables.
        """
        command = await self.prepare(extra_args, bin_dir=bin_dir, python=python)
        return AgentLaunch(command=command, env=dict(self.dist.env))


@dataclass(frozen=True)
class AgentLaunch:
    """How to start a registry agent: its command and its own environment variables."""

    command: list[str]
    env: dict[str, str] = field(default_factory=dict)


class Registry(BaseModel):
    """Top-level ACP registry response."""

    version: str
    agents: list[RegistryAgent]
    extensions: list[Any] = Field(default_factory=list)

    @field_validator("agents", mode="before")
    @classmethod
    def _skip_invalid_agents(cls, value: Any) -> Any:
        if not isinstance(value, list):
            return value
        valid: list[RegistryAgent] = []
        for index, item in enumerate(value):
            if isinstance(item, RegistryAgent):
                valid.append(item)
                continue
            try:
                valid.append(RegistryAgent.model_validate(item))
            except ValidationError as exc:
                agent_id = item.get("id") if isinstance(item, dict) else None
                logger.warning(
                    "Skipping invalid registry agent entry %s (index %d): %s",
                    agent_id or "<unknown>",
                    index,
                    exc,
                )
        return valid
