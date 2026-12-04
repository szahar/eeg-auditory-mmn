"""Cleaning-app callback and blocking run_app, driven through Dash's HTTP endpoint."""

import http.client
import json
import threading
import time

import mne
import numpy as np
import pytest

from eeg_auditory.cleaning_app import SelectionState, _free_port, build_app, run_app

OUTPUTS = [("ch-scatter", "figure"), ("ep-scatter", "figure"), ("heatmap", "figure"),
           ("selection", "children"), ("status", "children"), ("state", "data")]
INPUTS = [("ch-scatter", "selectedData"), ("ep-scatter", "selectedData"),
          ("ch-scatter", "clickData"), ("ep-scatter", "clickData"),
          ("confirm-btn", "n_clicks"), ("finalize-btn", "n_clicks"), ("metric", "value")]


@pytest.fixture
def data():
    info = mne.create_info(["Fz", "Cz", "Pz", "Oz"], 100.0, "eeg")
    rng = np.random.default_rng(0)
    raw = mne.io.RawArray(rng.normal(size=(4, 2000)) * 1e-5, info, verbose=False)
    epochs = mne.make_fixed_length_epochs(raw, duration=2.0, preload=True, verbose=False)
    return raw, epochs


def payload(changed, values, store):
    return {
        "output": ".." + "...".join(f"{i}.{p}" for i, p in OUTPUTS) + "..",
        "outputs": [{"id": i, "property": p} for i, p in OUTPUTS],
        "inputs": [{"id": i, "property": p, "value": values.get(f"{i}.{p}")} for i, p in INPUTS],
        "state": [{"id": "state", "property": "data", "value": store}],
        "changedPropIds": [changed],
    }


class Driver:
    """Sends callback requests and keeps the selection store between them."""

    def __init__(self, post):
        self.post = post
        self.store = SelectionState().to_store()
        self.values = {"metric.value": "var", "confirm-btn.n_clicks": 0, "finalize-btn.n_clicks": 0}

    def send(self, changed, value=None):
        if value is not None:
            self.values[changed] = value
        resp = self.post(payload(changed, self.values, self.store))
        out = resp["response"]
        self.store = out["state"]["data"]
        return out

    def click(self, button):
        key = f"{button}.n_clicks"
        return self.send(key, self.values[key] + 1)


def test_callback_selection_flow(data):
    raw, epochs = data
    app, result = build_app(raw, epochs, metrics=["var", "maxabs"], removal_mode="epochs")
    client = app.server.test_client()

    def post(body):
        r = client.post("/_dash-update-component", json=body)
        assert r.status_code == 200, r.data
        return r.get_json()

    d = Driver(post)
    box = {"points": [{"x": 1, "customdata": "Cz"}, {"x": 2, "customdata": "Pz"}]}
    d.send("ch-scatter.selectedData", box)
    assert d.store["selected_ch"] == ["Cz", "Pz"]

    # A click after a box selection toggles only the clicked point
    d.send("ch-scatter.clickData", {"points": [{"x": 1, "customdata": "Cz"}]})
    assert d.store["selected_ch"] == ["Pz"]

    d.send("ep-scatter.clickData", {"points": [{"x": 3, "customdata": 3}]})
    d.click("confirm-btn")
    assert d.store["confirmed_ch"] == ["Pz"] and d.store["confirmed_ep"] == [3]
    assert d.store["selected_ch"] == []

    out = d.click("finalize-btn")
    assert "again" in out["status"]["children"] and "FINAL_DATA" not in result
    d.send("metric.value", "maxabs")                 # another action cancels finalize
    assert d.store["finalize_armed"] is False
    d.click("finalize-btn")
    out = d.click("finalize-btn")
    assert "FINAL DATASET CREATED" in out["status"]["children"]
    assert len(result["FINAL_DATA"]["epochs"]) == len(epochs) - 1


def test_run_app_blocks_until_finalized(data):
    raw, epochs = data
    port = _free_port(8765)
    out = {}
    t = threading.Thread(target=lambda: out.update(
        final=run_app(raw, epochs, removal_mode="channels", port=port,
                      open_browser=False, poll_sec=0.05)), daemon=True)
    t.start()

    def post(body):
        for _ in range(100):                          # wait for the server to start
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("POST", "/_dash-update-component", json.dumps(body),
                             {"Content-Type": "application/json"})
                resp = conn.getresponse()
                assert resp.status == 200
                return json.loads(resp.read())
            except ConnectionRefusedError:
                time.sleep(0.05)
        raise RuntimeError("server did not start")

    d = Driver(post)
    d.send("ch-scatter.clickData", {"points": [{"x": 0, "customdata": "Fz"}]})
    d.click("confirm-btn")
    assert t.is_alive()                               # still waiting
    d.click("finalize-btn")
    d.click("finalize-btn")
    t.join(timeout=5)
    assert not t.is_alive()
    assert out["final"]["bad_ch"] == ["Fz"]
    assert out["final"]["raw"].info["bads"] == ["Fz"]
