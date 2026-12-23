"""Charts for the README and the weekly refresh."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUE = "#257de0"
# Each model keeps the same colour in every chart.
COLOURS = {
    "SARIMAX": "#257de0",
    "Prophet": "#f47230",
    "LightGBM": "#00b894",
    "Seasonal naive + growth": "#191919",
}


def _style(ax, title, subtitle, ylabel):
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=26)
    ax.text(0, 1.03, subtitle, transform=ax.transAxes, fontsize=9.5, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_forecast(df, forecast, model_name, path):
    """Recent history with the forecast and its 80% and 95% intervals."""
    history = df["deposits"].iloc[-30:].copy()
    # Month-end points would sit on the axis label of the following month, so plot day one.
    history.index = history.index.to_period("M").to_timestamp()
    forecast = forecast.set_axis(forecast.index.to_period("M").to_timestamp())
    dates = [history.index[-1], *forecast.index]

    def joined(column):
        return [history.iloc[-1], *forecast[column]]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.fill_between(
        dates, joined("lower_95"), joined("upper_95"), color="#cce3fd", lw=0, label="95% interval"
    )
    ax.fill_between(
        dates, joined("lower_80"), joined("upper_80"), color="#84b9f3", lw=0, label="80% interval"
    )
    ax.plot(history.index, history, color=INK, lw=2, label="Actual")
    ax.plot(dates, joined("forecast"), color=BLUE, lw=2, label="Forecast")
    end = forecast["forecast"].iloc[-1]
    ax.annotate(
        f"£{end:,.0f}bn",
        (forecast.index[-1], end),
        xytext=(6, 0),
        textcoords="offset points",
        va="center",
        color=INK,
        fontsize=10,
    )
    ax.yaxis.set_major_formatter(lambda value, _: f"£{value:,.0f}bn")
    ax.xaxis.set_major_formatter(DateFormatter("%b %Y"))
    ax.margins(x=0.08)
    ax.legend(frameon=False, loc="upper left", labelcolor=INK)
    _style(
        ax,
        "UK household deposits: six-month forecast",
        f"{model_name}, data to {df.index[-1]:%B %Y}. Axis does not start at zero.",
        "",
    )
    _save(fig, path)


def plot_accuracy(table, period, path):
    """RMSE by horizon for each model, leaving out the plain seasonal naive."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, colour in COLOURS.items():
        rmse = table.loc[name, "rmse"]
        dashed = "--" if name == "Seasonal naive + growth" else "-"
        ax.plot(rmse.index, rmse, color=colour, lw=2, ls=dashed, marker="o", ms=6, label=name)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Months ahead", color=MUTED)
    ax.legend(frameon=False, loc="upper left", labelcolor=INK)
    _style(
        ax,
        "Forecast error grows with the horizon",
        f"Back-test RMSE, {period}. Lower is better.",
        "RMSE (£bn)",
    )
    _save(fig, path)
