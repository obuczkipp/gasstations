"""Agent tests on the real network, shortened to a 3-day warm-up."""

import json
from types import SimpleNamespace

import pytest

from dispo_agent.agent import DispoAgent, LLMAgent, OfflineResponder
from dispo_agent.config import load_config
from dispo_agent.network import build_network


@pytest.fixture(scope="module")
def agent(tmp_path_factory):
    cfg = load_config()
    cfg["paths"]["outputs"] = str(tmp_path_factory.mktemp("out"))
    net = build_network(cfg)
    a = DispoAgent.at_date(cfg, net, "2023-06-04")
    a.run_cycle(write=True)
    return a


def test_cycle_outputs(agent):
    res = agent.last
    s = res.summary
    assert s["delivery_date"] == "2023-06-04"
    assert 0 < s["units_shipped"] <= s["units_needed"]
    assert s["units_shipped"] <= s["warehouse_supply_units"]
    assert (res.manifests["utilisation"] <= 1 + 1e-9).all()
    for f in res.files.values():
        assert open(f).read()


def test_tools_return_json_serialisable(agent):
    sid = agent.last.dispatch["station_id"].iloc[0]
    pid = int(agent.last.dispatch["product_id"].iloc[0])
    for name, args in [("get_plan_summary", {}), ("get_alerts", {}), ("get_station", {"station_id": sid}),
                       ("explain_line", {"station_id": sid, "product_id": pid}),
                       ("find_lines", {"abc": "A", "limit": 5}), ("what_if", {"supply_ratio": 0.8})]:
        out = agent.tools()[name](**args)
        json.dumps(out, default=str)
    wi = agent.tool_what_if(supply_ratio=0.7)
    assert wi["units_shipped_alt"] < wi["units_shipped_base"]


class FakeClient:
    """Mimics anthropic.messages.create: first asks for a tool, then answers."""

    def __init__(self):
        self.calls = []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        if len(self.calls) == 1:
            block = SimpleNamespace(type="tool_use", id="t1", name="get_plan_summary", input={})
            return SimpleNamespace(stop_reason="tool_use", content=[block])
        tool_result = kw["messages"][-1]["content"][0]
        assert tool_result["type"] == "tool_result" and "units_shipped" in tool_result["content"]
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text="ok")])


def test_llm_tool_loop(agent):
    client = FakeClient()
    llm = LLMAgent(agent, client=client)
    assert llm.ask("How many units go out tomorrow?") == "ok"
    assert len(client.calls) == 2
    assert client.calls[0]["tools"][0]["name"] == "get_plan_summary"


def test_offline_responder(agent):
    off = OfflineResponder(agent)
    assert "Dispo briefing" in off.ask("summary please")
    sid = agent.last.dispatch["station_id"].iloc[0]
    assert sid in off.ask(f"what about {sid}?")
