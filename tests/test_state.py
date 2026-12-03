from src.graph.state import add_or_reset, extend_or_reset, initial_state


def test_add_or_reset_sums_deltas():
    assert add_or_reset(2, 3) == 5
    assert add_or_reset(None, 1) == 1


def test_add_or_reset_none_starts_a_new_request():
    assert add_or_reset(7, None) == 0


def test_extend_or_reset():
    assert extend_or_reset(["a"], ["b"]) == ["a", "b"]
    assert extend_or_reset(["a"], None) == []
    assert extend_or_reset(None, ["x"]) == ["x"]


def test_initial_state_resets_per_request_counters_but_keeps_trip():
    state = initial_state("Plan a trip to Rome")

    assert state["llm_calls"] is None
    assert state["agent_errors"] is None
    # Absent on purpose so a follow-up can refine the previous trip.
    assert "trip" not in state
