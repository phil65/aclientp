"""The answer of the bundled clients to a permission request they grant on their own."""

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from aclientp.schema import RequestPermissionRequest, RequestPermissionResponse


def grant_permission(params: RequestPermissionRequest) -> RequestPermissionResponse:
    """Select an option that allows the tool call: once if offered, else always.

    ACP gives the order of the options no meaning. Without an option that allows it, the
    answer is ``cancelled`` instead of a choice nobody made.
    """
    from aclientp.schema import RequestPermissionResponse

    for kind in ("allow_once", "allow_always"):
        for option in params.options:
            if option.kind == kind:
                return RequestPermissionResponse.allowed(option.option_id)
    return RequestPermissionResponse.denied()
