"""**UNSTABLE**: v2 quota: ``quota/status`` and ``quota/status_update``.

The data of the ``-32003`` (Quota exceeded) error is
:class:`~aclientp.schema.v2.common.QuotaExceededErrorData`.

An agent that advertises the ``quota`` capability answers ``quota/status`` with a
snapshot of every quota pool it knows about and MAY send ``quota/status_update`` at any
time after ``initialize``. Each snapshot replaces the one the client holds.
"""

from collections.abc import Sequence  # noqa: TC003
from typing import Literal

from pydantic import MISSING

from aclientp.schema.lenient import DefaultOnError, SkipInvalidItems  # noqa: TC001
from aclientp.schema.v2.base import AnnotatedObject
from aclientp.schema.v2.common import QuotaMeterId, QuotaPoolId  # noqa: TC001


QuotaPoolState = Literal["available", "exhausted", "unavailable"] | str
"""**UNSTABLE**: Whether a quota pool can be used.

Clients MUST treat values they do not recognize as ``unavailable``. Values starting
with ``_`` are extensions.
"""

QuotaMeterStatus = Literal["ok", "warning", "exceeded"] | str
"""**UNSTABLE**: How close a quota meter is to its limit. Values starting with ``_`` are
extensions."""


class QuotaMeter(AnnotatedObject):
    """**UNSTABLE**: One measurement of a quota pool.

    For example a 5-hour window, a weekly window, a balance, or a spend cap. Every
    value is optional: agents report what their provider reports and MUST NOT make up
    a value the provider did not report.
    """

    meter_id: QuotaMeterId
    """Identifies the meter. Unique within its pool, stable across snapshots."""

    label: DefaultOnError[str | MISSING | None] = MISSING
    """Plain-text name for the meter, for example ``5-hour limit``."""

    used_percent: DefaultOnError[float | MISSING | None] = MISSING
    """Percentage of the limit that is used, from 0 to 100 (can be above 100)."""

    used: DefaultOnError[float | MISSING | None] = MISSING
    """Amount used in the current window or period, in ``unit``."""

    limit: DefaultOnError[float | MISSING | None] = MISSING
    """Size of the limit, in ``unit``. Not reported does not mean unlimited."""

    remaining: DefaultOnError[float | MISSING | None] = MISSING
    """Amount left, in ``unit``, for example a balance."""

    unit: DefaultOnError[str | MISSING | None] = MISSING
    """Unit of ``used``, ``limit`` and ``remaining``: an ISO 4217 currency code such as
    ``USD`` (amounts in the main unit), or a lowercase unit such as ``requests``,
    ``tokens`` or ``credits``."""

    window: DefaultOnError[str | MISSING | None] = MISSING
    """Length of the window or period as an ISO 8601 duration, such as ``PT5H`` or ``P7D``."""

    resets_at: DefaultOnError[str | MISSING | None] = MISSING
    """RFC 3339 timestamp of when the window or period resets."""

    status: DefaultOnError[QuotaMeterStatus | MISSING | None] = MISSING
    """How close the meter is to its limit, as judged by the agent or its provider."""


class QuotaPool(AnnotatedObject):
    """**UNSTABLE**: An allowance that usage counts against.

    For example a plan allowance, a per-model allowance, a credit balance, or a budget
    for extra usage.
    """

    pool_id: QuotaPoolId
    """Identifies the pool. Unique within the snapshot, stable across snapshots."""

    label: DefaultOnError[str | MISSING | None] = MISSING
    """Plain-text name for the pool, for example ``Plan usage``."""

    description: DefaultOnError[str | MISSING | None] = MISSING
    """Short plain-text description shown with the label, for example why the pool is
    unavailable."""

    state: DefaultOnError[QuotaPoolState | MISSING | None] = MISSING
    """Whether the pool can be used now; not reported means the agent does not know."""

    url: DefaultOnError[str | MISSING | None] = MISSING
    """Absolute URL of a page where the user can see the pool's usage or manage its
    limits, for example the provider's usage settings.

    A link from the agent: clients follow the rules for rendering agent content (open
    it only on a user action, safe schemes only)."""

    meters: DefaultOnError[SkipInvalidItems[Sequence[QuotaMeter]]]
    """The measurements of this pool, in display order. Can be empty."""


class QuotaStatusRequest(AnnotatedObject):
    """**UNSTABLE**: Request parameters for the ``quota/status`` method.

    Names no session: clients can send it at any time after ``initialize``.
    """


class QuotaStatusResponse(AnnotatedObject):
    """**UNSTABLE**: Response to the ``quota/status`` method: a full snapshot."""

    pools: DefaultOnError[SkipInvalidItems[Sequence[QuotaPool]]]
    """Every quota pool the agent knows about, in display order. Empty means no quota
    data for the accounts the agent uses."""


class QuotaStatusUpdateNotification(AnnotatedObject):
    """**UNSTABLE**: Sent by the agent when its quota data changes (``quota/status_update``).

    Each notification is a full snapshot that replaces the one the client holds.
    Agents SHOULD NOT send a snapshot equal to the last one sent on the connection.
    """

    pools: DefaultOnError[SkipInvalidItems[Sequence[QuotaPool]]]
    """Every quota pool the agent knows about, in display order. Empty means no quota
    data for the accounts the agent uses."""
