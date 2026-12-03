"""
Graph package.

The agents import ``src.graph.state`` and ``src.graph.graph`` imports the
agents, so eagerly re-exporting the graph here made the import order
matter (importing an agent first raised a circular ImportError). The
heavy exports are therefore resolved lazily on first attribute access.
"""

from src.graph.state import TravelState, initial_state

__all__ = [
    "TravelState",
    "build_graph",
    "get_travel_graph",
    "initial_state",
    "run_travel_agent",
]


def __getattr__(name: str):
    if name in ("build_graph", "get_travel_graph"):
        from src.graph import graph

        return getattr(graph, name)

    if name == "run_travel_agent":
        from src.graph.runner import run_travel_agent

        return run_travel_agent

    raise AttributeError(f"module 'src.graph' has no attribute {name!r}")
