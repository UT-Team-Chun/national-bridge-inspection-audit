"""How many facilities the xROAD list of a year holds, asked past the cache.

The national forecast registry deposits a blind forecast only while the target year's list holds
no facility (pre-registration ``docs/research/2026-11-22_national_registry_preregistration.md``,
change log 2026-12-04). ``XroadClient.year_open`` cannot tell that: the list endpoint has answered
200 for every year asked so far and never 400. On 2026-12-03 it answered 200 for FY2026 with 336
bytes (that reply was not kept; 336 bytes is exactly the size of the empty-list reply); the next
FY2026 reply, kept, held ``resultset.count`` 0 and an empty ``result``. The count can tell.

``parse_list_reply`` is strict: anything but a 200 whose JSON holds ``resultset.is_error`` false, a
whole-number ``resultset.count``, a ``result`` list and the asked year as
``metadata.parameter.nendo`` raises, so an answer we cannot read never counts as an empty list (a
400 included: the endpoint has never sent one, so its meaning is unknown).
``cgm_ml.eval.registry_elements.list_reply_count`` re-reads the kept replies with the same rules
(the ml package does not depend on this one); change both together.

This lives beside ``client.py`` and not in it, because the national S1 confirmation's final record
pins ``client.py``'s sha256 (``docs/research/measurements/national_s1_confirm/final.json``).
"""

import hashlib
import json
from dataclasses import dataclass, field

from gateways.xroad.client import HTTP_OK, XroadClient, XroadError


@dataclass(frozen=True)
class ListCheck:
    """One answer, past the cache, to how many facilities the list of a year holds."""

    year: int
    count: int  # facilities listed: ``resultset.count``, at least the length of ``result``
    body: bytes = field(repr=False)  # the reply as sent, kept as the record of the check

    @property
    def body_sha256(self) -> str:
        return hashlib.sha256(self.body).hexdigest()


def parse_list_reply(status: int, body: bytes, year: int) -> ListCheck:
    """Read one reply of ``/list/<year>``; raise ``XroadError`` unless it can be counted."""
    path = f"/list/{year}"
    if status != HTTP_OK:
        raise XroadError(status, path, body)
    try:
        data = json.loads(body)
    except ValueError:
        raise XroadError(status, path, body) from None
    resultset = data.get("resultset") if isinstance(data, dict) else None
    metadata = data.get("metadata") if isinstance(data, dict) else None
    parameter = metadata.get("parameter") if isinstance(metadata, dict) else None
    count = resultset.get("count") if isinstance(resultset, dict) else None
    result = data.get("result") if isinstance(data, dict) else None
    nendo = parameter.get("nendo") if isinstance(parameter, dict) else None
    readable = (
        isinstance(resultset, dict)
        and resultset.get("is_error") is False
        and isinstance(count, int)
        and not isinstance(count, bool)
        and count >= 0
        and isinstance(result, list)
        and isinstance(nendo, int)
        and not isinstance(nendo, bool)
        and nendo == year
    )
    if not readable:
        raise XroadError(status, path, body)
    return ListCheck(year=year, count=max(count, len(result)), body=body)


def ask_list(client: XroadClient, year: int) -> tuple[int, bytes]:
    """Send one list request for one facility of ``year`` past the cache; return (status, body).

    Paced, counted and logged like any other request of ``client``. Nothing is read, so a caller
    can keep the reply before it parses it.
    """
    payload = json.dumps({"querys": [], "limit": 1, "offset": 0}, sort_keys=True).encode()
    reply = client._send(f"/list/{year}", payload)  # noqa: SLF001 (the package's own transport, as year_open)
    return reply.status, reply.body


def year_listed(client: XroadClient, year: int) -> ListCheck:
    """Count the facilities the list of ``year`` holds: one list request for one facility."""
    return parse_list_reply(*ask_list(client, year), year)
