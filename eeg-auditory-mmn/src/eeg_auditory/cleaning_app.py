"""Interactive Dash app to select bad channels or bad epochs.

Usage::

    final = run_app(raw, epochs, metrics=["maxabs", "var", "zvalue"],
                    removal_mode="channels")

The app opens in your web browser and ``run_app`` waits until you finalize.

Selection
---------
* Click a point, or box/lasso-select several, to toggle them (yellow).
* "Confirm selection" moves the yellow points to the removed set; they
  disappear from the plots so the remaining data can be re-inspected.
* "Finalize dataset" (click twice) returns the result to the script.

Epoch numbers are 1-based positions in the ``epochs`` object given to the app.
"""

from __future__ import annotations

import socket
import threading
import time
import webbrowser
from dataclasses import dataclass, field

import numpy as np
import plotly.graph_objects as go

from .metrics import METRICS, compute_metrics

REMOVAL_MODES = ("channels", "epochs")


# =============================================================================
# Figures
# =============================================================================
def create_figures(data, ch_names, epoch_idx, bad_ch, bad_ep, metric):
    """Channel scatter, epoch scatter and channel x epoch heatmap."""
    _, n_channels, _ = data.shape
    epoch_idx = list(epoch_idx)
    ch_metric, ep_metric, heat = compute_metrics(data, metric)

    heat_fig = go.Figure(go.Heatmap(z=heat, x=epoch_idx, y=list(ch_names),
                                    colorscale="magma", colorbar=dict(title=metric)))
    if epoch_idx:
        x0, x1 = min(epoch_idx) - 0.5, max(epoch_idx) + 0.5
        for i, ch in enumerate(ch_names):
            if ch in bad_ch:
                heat_fig.add_shape(type="rect", x0=x0, x1=x1, y0=i - 0.5, y1=i + 0.5,
                                   line=dict(color="yellow", width=2),
                                   fillcolor="rgba(255,255,0,0.15)")
    for ep in epoch_idx:
        if ep in bad_ep:
            heat_fig.add_shape(type="rect", x0=ep - 0.5, x1=ep + 0.5,
                               y0=-0.5, y1=n_channels - 0.5,
                               line=dict(color="yellow", width=2),
                               fillcolor="rgba(255,255,0,0.10)")
    heat_fig.update_layout(xaxis_title="Epoch", yaxis_title="Channel",
                           height=300 + 15 * n_channels,
                           yaxis=dict(autorange="reversed"))

    ch_fig = go.Figure(go.Scatter(
        x=list(range(n_channels)), y=ch_metric, mode="markers",
        marker=dict(size=10, color=["yellow" if ch in bad_ch else "blue" for ch in ch_names]),
        text=list(ch_names), customdata=list(ch_names),
    ))
    ch_fig.update_layout(dragmode="select", title=f"Channels - {metric}",
                         xaxis=dict(tickvals=list(range(n_channels)), ticktext=list(ch_names)),
                         yaxis_title=metric, height=250)

    ep_fig = go.Figure(go.Scatter(
        x=epoch_idx, y=ep_metric, mode="markers", customdata=epoch_idx,
        marker=dict(size=10, color=["yellow" if ep in bad_ep else "blue" for ep in epoch_idx]),
    ))
    ep_fig.update_layout(dragmode="select", title=f"Epochs - {metric}",
                         xaxis_title="Epoch", yaxis_title=metric, height=250)

    return ch_fig, ep_fig, heat_fig


# =============================================================================
# Selection state (kept free of Dash so it can be unit-tested)
# =============================================================================
@dataclass
class SelectionState:
    selected_ch: set = field(default_factory=set)
    selected_ep: set = field(default_factory=set)
    confirmed_ch: set = field(default_factory=set)
    confirmed_ep: set = field(default_factory=set)
    finalize_armed: bool = False

    @classmethod
    def from_store(cls, d: dict | None) -> SelectionState:
        d = d or {}
        return cls(set(d.get("selected_ch", [])), set(d.get("selected_ep", [])),
                   set(d.get("confirmed_ch", [])), set(d.get("confirmed_ep", [])),
                   bool(d.get("finalize_armed", False)))

    def to_store(self) -> dict:
        return {"selected_ch": sorted(self.selected_ch), "selected_ep": sorted(self.selected_ep),
                "confirmed_ch": sorted(self.confirmed_ch), "confirmed_ep": sorted(self.confirmed_ep),
                "finalize_armed": self.finalize_armed}

    @staticmethod
    def _toggle(target: set, items) -> None:
        for it in items:
            target.symmetric_difference_update({it})

    def toggle_channels(self, names) -> None:
        self._toggle(self.selected_ch, names)

    def toggle_epochs(self, epochs) -> None:
        self._toggle(self.selected_ep, [int(e) for e in epochs])

    def confirm(self) -> None:
        self.confirmed_ch |= self.selected_ch
        self.confirmed_ep |= self.selected_ep
        self.selected_ch, self.selected_ep = set(), set()


def _points_channels(event, ch_names):
    if not event or "points" not in event:
        return []
    return [p.get("customdata", ch_names[int(p["x"])]) for p in event["points"]]


def _points_epochs(event):
    if not event or "points" not in event:
        return []
    return [int(p.get("customdata", p["x"])) for p in event["points"]]


def finalize(state: SelectionState, raw, epochs, removal_mode: str) -> tuple[dict, str]:
    """Build the final dataset from the confirmed selection."""
    bad_ch, bad_ep = sorted(state.confirmed_ch), sorted(state.confirmed_ep)
    final = {"removal_mode": removal_mode, "bad_ch": bad_ch, "bad_ep": bad_ep}

    if removal_mode == "channels":
        raw_clean = raw.copy()
        raw_clean.info["bads"] = bad_ch
        final["raw"] = raw_clean
        status = f"FINAL DATASET CREATED (channels)\nBad channels: {bad_ch}"
        if bad_ep:
            status += f"\nNote: selected epochs {bad_ep} are not removed in 'channels' mode."
    else:
        keep = [i for i in range(len(epochs)) if (i + 1) not in state.confirmed_ep]
        epochs_clean = epochs.copy()[keep]
        final["epochs"] = epochs_clean
        status = (f"FINAL DATASET CREATED (epochs)\n"
                  f"Original: {len(epochs)} | removed: {len(bad_ep)} | "
                  f"remaining: {len(epochs_clean)}")
        if bad_ch:
            status += f"\nNote: selected channels {bad_ch} are not removed in 'epochs' mode."
    return final, status


# =============================================================================
# Dash app
# =============================================================================
def _free_port(preferred: int = 8050) -> int:
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue
    raise RuntimeError("No free port found.")


def build_app(raw, epochs, metrics=("maxabs", "var", "zvalue"),
              removal_mode="channels", result=None):
    """Create the Dash app (without running it). ``result`` receives ``FINAL_DATA``."""
    import dash
    from dash import Input, Output, State, ctx, dcc, html

    if removal_mode not in REMOVAL_MODES:
        raise ValueError(f"removal_mode must be one of {REMOVAL_MODES}")
    unknown = set(metrics) - set(METRICS)
    if unknown:
        raise ValueError(f"Unknown metrics {unknown}; choose from {METRICS}")
    result = {} if result is None else result

    data_all = epochs.get_data()                       # (epochs, channels, times)
    ch_names_all = list(epochs.ch_names)
    epoch_numbers = np.arange(1, data_all.shape[0] + 1)

    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    app.layout = html.Div([
        html.H3(f"Interactive EEG cleaning - remove {removal_mode}"),
        html.Div([
            html.Label("Metric", style={"fontWeight": "bold", "marginRight": "10px"}),
            dcc.Dropdown(id="metric", options=list(metrics), value=metrics[0],
                         clearable=False, style={"width": "220px", "display": "inline-block"}),
        ], style={"marginBottom": "16px"}),
        dcc.Store(id="state", data=SelectionState().to_store()),
        dcc.Graph(id="ch-scatter"),
        dcc.Graph(id="ep-scatter"),
        dcc.Graph(id="heatmap"),
        html.Button("Confirm selection", id="confirm-btn", n_clicks=0,
                    style={"marginTop": "12px", "marginRight": "8px"}),
        html.Button("Finalize dataset", id="finalize-btn", n_clicks=0,
                    style={"marginTop": "12px"}),
        html.H4("Current selection", style={"marginTop": "20px"}),
        html.Div(id="selection", style={"whiteSpace": "pre-line", "fontFamily": "monospace"}),
        html.H4("Status"),
        html.Div(id="status", style={"whiteSpace": "pre-line", "fontWeight": "bold"}),
    ])

    @app.callback(
        Output("ch-scatter", "figure"), Output("ep-scatter", "figure"),
        Output("heatmap", "figure"), Output("selection", "children"),
        Output("status", "children"), Output("state", "data"),
        Input("ch-scatter", "selectedData"), Input("ep-scatter", "selectedData"),
        Input("ch-scatter", "clickData"), Input("ep-scatter", "clickData"),
        Input("confirm-btn", "n_clicks"), Input("finalize-btn", "n_clicks"),
        Input("metric", "value"),
        State("state", "data"),
    )
    def update(ch_sel, ep_sel, ch_click, ep_click, _n_confirm, _n_final, metric, store):
        state = SelectionState.from_store(store)
        trig = next(iter(ctx.triggered_prop_ids), None) if ctx.triggered else None

        status = None
        if trig == "ch-scatter.selectedData":
            state.toggle_channels(_points_channels(ch_sel, ch_names_all))
        elif trig == "ch-scatter.clickData":
            state.toggle_channels(_points_channels(ch_click, ch_names_all))
        elif trig == "ep-scatter.selectedData":
            state.toggle_epochs(_points_epochs(ep_sel))
        elif trig == "ep-scatter.clickData":
            state.toggle_epochs(_points_epochs(ep_click))
        elif trig == "confirm-btn.n_clicks":
            state.confirm()
        elif trig == "finalize-btn.n_clicks":
            if not state.finalize_armed:
                state.finalize_armed = True
                status = "Click 'Finalize dataset' again to confirm."
            else:
                result["FINAL_DATA"], status = finalize(state, raw, epochs, removal_mode)
                state.finalize_armed = False

        if trig != "finalize-btn.n_clicks":
            state.finalize_armed = False      # any other action cancels a pending finalize

        if status is None:
            status = (f"Removed so far: channels {sorted(state.confirmed_ch)} | "
                      f"epochs {sorted(state.confirmed_ep)}")

        keep_ch = [i for i, ch in enumerate(ch_names_all) if ch not in state.confirmed_ch]
        keep_ep = [i for i, ep in enumerate(epoch_numbers) if ep not in state.confirmed_ep]
        data = data_all[np.ix_(keep_ep, keep_ch, np.arange(data_all.shape[2]))]
        ch_names = [ch_names_all[i] for i in keep_ch]
        ep_idx = [int(epoch_numbers[i]) for i in keep_ep]

        figs = create_figures(data, ch_names, ep_idx,
                              state.selected_ch & set(ch_names),
                              state.selected_ep & set(ep_idx), metric)

        selection = (f"Selected (yellow)\n  channels : {sorted(state.selected_ch)}\n"
                     f"  epochs   : {sorted(state.selected_ep)}\n\n"
                     f"Confirmed (hidden)\n  channels : {sorted(state.confirmed_ch)}\n"
                     f"  epochs   : {sorted(state.confirmed_ep)}")
        return (*figs, selection, status, state.to_store())

    return app, result


def run_app(raw, epochs, metrics=("maxabs", "var", "zvalue"), removal_mode="channels",
            port: int | None = None, open_browser: bool = True, poll_sec: float = 0.5) -> dict:
    """Serve the cleaning app locally and block until the selection is finalized.

    Returns the final dict: ``removal_mode``, ``bad_ch``, ``bad_ep`` and either
    ``raw`` (channels mode, bad channels marked) or ``epochs`` (epochs mode,
    bad epochs removed). Press Ctrl+C in the terminal to abort.
    """
    app, result = build_app(raw, epochs, metrics=metrics, removal_mode=removal_mode)
    port = port or _free_port()
    url = f"http://127.0.0.1:{port}/"

    server = threading.Thread(
        target=app.run,
        kwargs=dict(host="127.0.0.1", port=port, debug=False, use_reloader=False),
        daemon=True,                      # stops with the script
    )
    server.start()
    print(f"\nCleaning app ({removal_mode}) running at {url}\n"
          "Select points -> 'Confirm selection' -> 'Finalize dataset' (twice). "
          "Ctrl+C to abort.")
    if open_browser:
        webbrowser.open(url)

    try:
        while "FINAL_DATA" not in result:
            time.sleep(poll_sec)
    except KeyboardInterrupt:
        raise SystemExit("Cleaning aborted by user.") from None

    final = result["FINAL_DATA"]
    print(f"Finalized: bad channels {final['bad_ch']} | bad epochs {final['bad_ep']}")
    return final
