"""Turn a query result + chart spec into a Plotly figure (or None)."""
from __future__ import annotations

import pandas as pd
import plotly.express as px

COLOR = "#2563eb"


def _numeric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def make_chart(df: pd.DataFrame, spec: dict | None = None):
    """Build a chart. Uses the template's spec when it fits, else guesses."""
    if df is None or df.empty or len(df.columns) < 2 or len(df) < 2:
        return None
    spec = dict(spec or {})
    kind = spec.get("type")
    try:
        if kind == "heatmap":
            pivot = df.pivot_table(index=spec["index"], columns=spec["columns"], values=spec["values"])
            fig = px.imshow(pivot, text_auto=".0f", aspect="auto", color_continuous_scale="Blues",
                            labels={"x": spec["columns"].replace("_", " "), "y": spec["index"].replace("_", " "),
                                    "color": spec["values"].replace("_", " ")})
            return fig

        numeric = _numeric_columns(df)
        x = spec.get("x") if spec.get("x") in df.columns else df.columns[0]
        y = spec.get("y") if spec.get("y") in df.columns else next((c for c in numeric if c != x), None)
        if y is None:
            return None
        if kind is None:  # guess: time-like first column -> line, else bar
            kind = "line" if any(w in str(x).lower() for w in ("month", "date", "year")) else "bar"
        color = spec.get("color") if spec.get("color") in df.columns else None
        plot_df = df.copy()
        if color:
            plot_df[color] = plot_df[color].astype(str)
        if kind == "line":
            fig = px.line(plot_df, x=x, y=y, markers=True, color=color)
        else:
            fig = px.bar(plot_df.head(50), x=x, y=y, color=color, barmode="group")
        if not color:
            fig.update_traces(marker_color=COLOR) if kind == "bar" else fig.update_traces(line_color=COLOR)
        fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), height=380,
                          xaxis_title=str(x).replace("_", " "), yaxis_title=str(y).replace("_", " "))
        if kind == "bar":
            fig.update_xaxes(type="category")
        return fig
    except Exception:
        return None
