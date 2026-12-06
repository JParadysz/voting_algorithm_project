# System tolerujący uszkodzenia czujników lub błędy obliczeniowe z głosowaniem

Symulacja algorytmów głosowania (voting algorithms) odpornych na zakłócenia oraz uszkodzenia czujników w systemach pomiarowych.

## Cele projektu
- Celem projektu jest porównanie różnych systemów głosowania względem danych szumów.
- Zagadnienia teoretyczne projektu omówione są w dokumencie niduc-g2.pdf

## Wymagania

- Python `>= 3.14`
- [uv](https://docs.astral.sh/uv/) (zalecane) lub `pip`

Zależności:
- `numpy >= 2.5.4`
- `matplotlib >= 3.11.2`

## Uruchomienie

Z użyciem `uv`:

```bash
uv sync
uv run python src/main.py
```

Lub bezpośrednio w skonfigurowanym środowisku Python:

```bash
python src/main.py
```

Po uruchomieniu skrypt wykona 4 scenariusze symulacyjne (po 100 próbek każdy) i zapisze wyniki w katalogu głównym:
- `out_predictor_gauss.csv` / `out_predictor_gauss.png` — predyktor pierwszego rzędu (szum Gaussa)
- `out_predictor_emi.csv` / `out_predictor_emi.png` — predyktor pierwszego rzędu (szum Gaussa + impulsy EMI)
- `out_smoothing_drift.csv` / `out_smoothing_drift.png` — algorytm wygładzający (długoterminowy dryft)
- `out_smoothing_turbulence.csv` / `out_smoothing_turbulence.png` — algorytm wygładzający (szum turbulentny)
- `out_comparison.png` — zbiorczy wykres porównawczy wszystkich scenariuszy

## Struktura projektu

- `src/main.py` — główny punkt uruchomienia symulacji
- `src/simulation/generators.py` — generatory sygnałów (`SineWaveGenerator`, `SquareWaveGenerator`, `ExponentialResponseGenerator`)
- `src/simulation/distortions.py` — modele zakłóceń (`GaussianNoise`, `ConstantBias`, `TurbulenceNoise`, `EMISpikes`, `LongTermDrift`, `PowerLineInterference`, `QuantizationNoise`)
- `src/simulation/sensors.py` — model czujnika (`Sensor`)
- `src/simulation/voters.py` — algorytmy głosowania (`WeightedVoter`, `PredictorCorrectorVoter`, `SmoothingVoter`)
- `src/simulation/engine.py` — silnik symulacji (`SimulationEngine`, `SimulationResult`)
- `src/simulation/presets.py` — predefiniowane scenariusze symulacyjne
- `src/simulation/exporters.py` — eksport wyników do formatu CSV (`CSVExporter`)
- `src/simulation/plotters.py` — generowanie wykresów (`ResultPlotter`)
