from embedding_service.service.connections import ConnectionAges

CALLER = ("10.0.0.7", 41000)
OTHER = ("10.0.0.7", 41001)


class Clock:
    """A clock the test moves by hand."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def ages(max_age: float, clock: Clock, factor: float = 1.0) -> ConnectionAges:
    return ConnectionAges(max_age, clock=clock, spread=lambda low, high: factor)


def test_a_new_connection_is_kept() -> None:
    assert ages(30, Clock()).should_close(CALLER) is False


def test_a_connection_is_ended_once_it_is_old_enough() -> None:
    clock = Clock()
    connections = ages(30, clock)
    connections.should_close(CALLER)

    clock.now += 29
    assert connections.should_close(CALLER) is False
    clock.now += 1
    assert connections.should_close(CALLER) is True


def test_after_it_was_ended_the_caller_starts_a_new_connection() -> None:
    clock = Clock()
    connections = ages(30, clock)
    connections.should_close(CALLER)
    clock.now += 30
    connections.should_close(CALLER)  # ended

    # The same address and port again: a new connection with a new age.
    assert connections.should_close(CALLER) is False
    clock.now += 29
    assert connections.should_close(CALLER) is False


def test_each_connection_has_its_own_age() -> None:
    clock = Clock()
    connections = ages(30, clock)
    connections.should_close(CALLER)
    clock.now += 20
    connections.should_close(OTHER)

    clock.now += 10
    assert connections.should_close(CALLER) is True
    assert connections.should_close(OTHER) is False


def test_the_age_is_spread_around_the_setting() -> None:
    clock = Clock()
    asked: list[tuple[float, float]] = []

    def spread(low: float, high: float) -> float:
        asked.append((low, high))
        return 1.2

    connections = ConnectionAges(30, clock=clock, spread=spread)
    connections.should_close(CALLER)

    clock.now += 35
    assert connections.should_close(CALLER) is False  # 30 s x 1.2 = 36 s
    clock.now += 1
    assert connections.should_close(CALLER) is True
    assert asked == [(0.8, 1.2)]


def test_zero_switches_it_off() -> None:
    clock = Clock()
    connections = ages(0, clock)
    connections.should_close(CALLER)

    clock.now += 3600
    assert connections.should_close(CALLER) is False
    assert len(connections) == 0


def test_a_request_without_a_caller_address_is_left_alone() -> None:
    assert ages(30, Clock()).should_close(None) is False


def test_connections_the_caller_closed_itself_are_forgotten() -> None:
    clock = Clock()
    connections = ages(30, clock)
    connections.should_close(CALLER)  # never heard of again

    clock.now += 61  # its time (30 s) plus a whole maximum age
    connections.should_close(OTHER)

    assert len(connections) == 1
