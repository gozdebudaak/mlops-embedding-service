"""How long a caller may keep one connection to this process.

A caller that sends many requests opens a connection once and keeps it
("keep-alive"). In Kubernetes the Service chooses a pod at the moment a
connection is opened, not for each request. A connection that is never closed
therefore stays with the pod it first reached: a pod that the autoscaler adds
later gets no request from the callers that are already connected (measured:
see "Autoscaling" in the README).

So the process ends each connection after a while. It does not cut it: it
adds the header "Connection: close" to one answer. The caller reads the
answer, closes the connection and opens a new one for its next request, and
the Service chooses again. No request is lost. nginx (keepalive_time), Envoy
(max_connection_duration) and gRPC (MAX_CONNECTION_AGE) have a setting for
the same purpose.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable

# Each connection gets an age of its own between 80 % and 120 % of the
# setting. Callers that connected in the same second (after a deploy, at the
# start of a load test) would otherwise all reconnect in the same second,
# again and again.
SPREAD = (0.8, 1.2)


class ConnectionAges:
    """Remembers when each connection was first seen and says when to end it.

    The web server does not tell the application when a connection opens or
    closes. A connection is recognised by the address and port of its caller,
    which stay the same for as long as it is open.
    """

    def __init__(
        self,
        max_age: float,
        clock: Callable[[], float] = time.monotonic,
        spread: Callable[[float, float], float] = random.uniform,
    ) -> None:
        self.max_age = max_age
        self._clock = clock
        self._spread = spread
        # Caller (address, port) -> the time from which the connection is
        # ended with the next answer.
        self._ends_at: dict[tuple[str, int], float] = {}

    def __len__(self) -> int:
        return len(self._ends_at)

    def should_close(self, caller: tuple[str, int] | None) -> bool:
        """Called once per request. True: end the connection with this answer."""
        if self.max_age <= 0 or caller is None:
            return False
        now = self._clock()
        caller = (caller[0], caller[1])
        ends_at = self._ends_at.get(caller)
        if ends_at is None:
            self._forget_closed(now)
            self._ends_at[caller] = now + self.max_age * self._spread(*SPREAD)
            return False
        if now < ends_at:
            return False
        del self._ends_at[caller]
        return True

    def _forget_closed(self, now: float) -> None:
        """Drop connections that the caller closed itself.

        Nobody reports those, so their entries would stay for ever. An entry
        that is a whole maximum age past its time belongs to a connection
        that sends nothing any more.
        """
        gone = [caller for caller, ends_at in self._ends_at.items() if now > ends_at + self.max_age]
        for caller in gone:
            del self._ends_at[caller]
