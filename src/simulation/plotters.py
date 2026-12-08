from pathlib import Path
from typing import Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from simulation.engine import SimulationResult

# Rozmiary (cale) i DPI plików wynikowych - wspólne dla trybu bez GUI i zapisu z GUI,
# dzięki czemu oba dają identyczne obrazy.
FIGURE_SIZE_DATA = (13, 6.5)
FIGURE_SIZE_VOTERS = (13, 10)
SAVE_DPI = 150


class ResultPlotter:
  """Rysuje wyniki symulacji na dwóch osobnych wykresach: odczyty sensorów (_data) oraz wyniki voterów i RMSE (_voters)."""

  @staticmethod
  def _add_name_suffix(filepath: Path, suffix: str) -> Path:
    path = Path(filepath)
    return path.with_name(f"{path.stem}{suffix}{path.suffix}")

  @staticmethod
  def _add_top_headroom(ax: Axes, fraction: float = 0.25) -> None:
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax + (ymax - ymin) * fraction)

  @staticmethod
  def plot_data_to_figure(result: SimulationResult, fig: Figure) -> None:
    """Rysuje na przekazanej figurze odczyty czujników (_data)."""
    fig.clear()
    ax_data = fig.subplots()
    ax_data.plot(result.time, result.reference, "k--", lw=2,
                 label=result.reference_name)
    for sid, row in zip(result.sensor_ids, result.readings):
      ax_data.plot(result.time, row, lw=0.8, alpha=0.6, label=sid)
    ax_data.set_xlabel("Czas [rad]")
    ax_data.set_ylabel("Amplituda")
    ax_data.set_title("Odczyty czujników")
    ResultPlotter._add_top_headroom(ax_data, fraction=0.2)
    ax_data.legend(loc="upper right", ncol=2, fontsize=9)
    ax_data.grid(alpha=0.3)
    fig.tight_layout()

  @staticmethod
  def plot_voters_to_figure(result: SimulationResult, fig: Figure) -> None:
    """Rysuje na przekazanej figurze wyniki voterów oraz błąd / RMSE (_voters)."""
    fig.clear()
    ax_top, ax_err = fig.subplots(
        2, 1, sharex=True,
        gridspec_kw={"height_ratios": [2, 1]},
    )

    ax_top.plot(result.time, result.reference, "k--", lw=2,
                label=result.reference_name)
    for name, c in result.consensus.items():
      ax_top.plot(result.time, c, lw=1.8, label=name)
    ax_top.set_ylabel("Amplituda")
    ax_top.set_title("Wyniki głosowania")
    ResultPlotter._add_top_headroom(ax_top, fraction=0.18)
    ax_top.legend(loc="upper right", ncol=1, fontsize=9)
    ax_top.grid(alpha=0.3)

    rmse = result.rmse()
    for name, c in result.consensus.items():
      nan_pct = 100.0 * np.isnan(c).mean()
      ax_err.plot(
          result.time, c - result.reference, lw=1.2,
          label=f"{name} (RMSE={rmse[name]:.3f}, NaN={nan_pct:.1f}%)"
      )

    ax_err.axhline(0, color="k", lw=0.8)
    ax_err.set_xlabel("Czas [rad]")
    ax_err.set_ylabel("Błąd")
    ax_err.set_title("Błąd względem sygnału referencyjnego")
    ResultPlotter._add_top_headroom(ax_err, fraction=0.35)
    ax_err.legend(loc="upper right", ncol=1, fontsize=9)
    ax_err.grid(alpha=0.3)
    fig.tight_layout()

  @staticmethod
  def save(result: SimulationResult, filepath: Path,
           dpi: int = SAVE_DPI) -> Tuple[Path, Path]:
    """Zapisuje oba wykresy (<nazwa>_data.<ext> i <nazwa>_voters.<ext>) bez użycia pyplot.

    Nie tworzy żadnych okien, więc można to bezpiecznie wywołać z GUI.
    Rozmiar i DPI są takie same jak w plot(). Zwraca ścieżki obu plików.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    data_path = ResultPlotter._add_name_suffix(filepath, "_data")
    voters_path = ResultPlotter._add_name_suffix(filepath, "_voters")

    fig_data = Figure(figsize=FIGURE_SIZE_DATA)
    ResultPlotter.plot_data_to_figure(result, fig_data)
    fig_data.savefig(data_path, dpi=dpi)

    fig_voters = Figure(figsize=FIGURE_SIZE_VOTERS)
    ResultPlotter.plot_voters_to_figure(result, fig_voters)
    fig_voters.savefig(voters_path, dpi=dpi)
    return data_path, voters_path

  @staticmethod
  def plot(result: SimulationResult, filepath: Optional[Path] = None,
           show: bool = False, dpi: int = SAVE_DPI):
    fig_data = plt.figure(figsize=FIGURE_SIZE_DATA)
    ResultPlotter.plot_data_to_figure(result, fig_data)

    fig_voters = plt.figure(figsize=FIGURE_SIZE_VOTERS)
    ResultPlotter.plot_voters_to_figure(result, fig_voters)

    if filepath is not None:
      fig_data.savefig(
          ResultPlotter._add_name_suffix(filepath, "_data"), dpi=dpi
      )
      fig_voters.savefig(
          ResultPlotter._add_name_suffix(filepath, "_voters"), dpi=dpi
      )

    if show:
      plt.show()

    plt.close(fig_data)
    plt.close(fig_voters)