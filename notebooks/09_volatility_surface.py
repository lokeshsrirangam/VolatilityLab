
import pandas as pd
import plotly.graph_objects as go

df = pd.read_csv("data/features/options_iv.csv")

# Average call and put IV at the same strike/expiry
surface_data = (
    df.groupby(["expiry", "strike"])["implied_volatility"]
    .mean()
    .reset_index()
)

surface_data["expiry"] = pd.to_datetime(
    surface_data["expiry"]
)

pivot = surface_data.pivot(
    index="expiry",
    columns="strike",
    values="implied_volatility"
)

fig = go.Figure(
    data=[
        go.Surface(
            x=pivot.columns,
            y=pivot.index.astype(str),
            z=pivot.values * 100
        )
    ]
)

fig.update_layout(
    title="NIFTY Implied Volatility Surface",
    scene=dict(
        xaxis_title="Strike",
        yaxis_title="Expiry",
        zaxis_title="Implied Volatility (%)"
    )
)

fig.show()
