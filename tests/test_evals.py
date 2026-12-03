import importlib

from evals import run_evals


def test_field_matching_rules():
    assert run_evals.field_matches("destination", "New York", "New York City")
    assert run_evals.field_matches("budget_amount", 1000, 1005)
    assert not run_evals.field_matches("budget_amount", 1000, 1100)
    assert run_evals.field_matches("budget_currency", "EUR", "eur")
    assert not run_evals.field_matches("duration_days", 7, None)


def test_scenarios_are_well_formed():
    from src.agents.schemas import TripRequest

    scenarios = run_evals.load_scenarios()
    ids = [s["id"] for s in scenarios]

    assert len(ids) == len(set(ids))
    for scenario in scenarios:
        # Every expected field must exist on the schema.
        assert set(scenario["expect"]) <= set(TripRequest.model_fields)


def test_parser_intake_suite_runs_without_any_api_key():
    report = run_evals.run_intake(run_evals.load_scenarios(limit=3), ["parser"])

    assert report["summary"]["parser"]["errors"] == 0
    assert "| parser |" in run_evals.intake_markdown({**report, "timestamp": "t", "model": "none"})


def test_e2e_suite_measures_the_critic(monkeypatch):
    def fake_stream(query):
        yield {"type": "node", "node": "critic_agent", "critique": {"passed": False}}
        yield {"type": "node", "node": "critic_agent", "critique": {"passed": True}}
        yield {
            "type": "result", "revisions": 1, "llm_calls": 5, "agent_errors": [],
            "trip": {"destination": "Tokyo", "duration_days": 7},
            "critique": {"passed": True, "score": 1.0, "checks": []},
        }

    runner = importlib.import_module("src.graph.runner")
    monkeypatch.setattr(runner, "stream_travel_agent", fake_stream)

    report = run_evals.run_e2e(run_evals.load_scenarios(only=["tokyo-classic"]))

    assert report["summary"]["first_draft_pass_rate"] == 0.0
    assert report["summary"]["final_pass_rate"] == 1.0
    assert report["summary"]["mean_revisions"] == 1
    assert "Critic pass rate, first draft | 0%" in run_evals.e2e_markdown(
        {**report, "timestamp": "t", "model": "m", "max_revisions": 2}
    )
