from pathlib import Path
from typing import Optional
import matplotlib.pyplot as plt
from simulation.engine import SimulationResult

from pathlib import Path
from typing import Optional
import matplotlib.pyplot as plt
import numpy as np


class ResultPlotter:
  """Rysuje wyniki symulacji na dwóch osobnych wykresach: odczyty sensorów (_data) oraz wyniki voterów i RMSE (_voters)."""

  @staticmethod
  def _add_name_suffix(filepath: Path, suffix: str) -> Path:
    path = Path(filepath)
    return path.with_name(f"{path.stem}{suffix}{path.suffix}")

  @staticmethod
  def _add_top_headroom(ax: plt.Axes, fraction: float = 0.25) -> None:
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax + (ymax - ymin) * fraction)

  @staticmethod
  def plot(result: SimulationResult, filepath: Optional[Path] = None,
           show: bool = False):
    # 1. Wykres danych z czujników (_data)
    fig_data, ax_data = plt.subplots(figsize=(13, 6.5))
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
    fig_data.tight_layout()

    # 2. Wykres wyników voterów oraz błędu / RMSE (_voters)
    fig_voters, (ax_top, ax_err) = plt.subplots(
        2, 1, figsize=(13, 10), sharex=True,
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
    fig_voters.tight_layout()

    if filepath is not None:
      fig_data.savefig(
          ResultPlotter._add_name_suffix(filepath, "_data"), dpi=150
      )
      fig_voters.savefig(
          ResultPlotter._add_name_suffix(filepath, "_voters"), dpi=150
      )

    if show:
      plt.show()

    plt.close(fig_data)
    plt.close(fig_voters)