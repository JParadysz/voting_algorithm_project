from pathlib import Path
import numpy as np
from simulation.presets import SimulationTemperature, SimulationSinus

def main():
  SimulationSinus.run(100, Path("results/sin_03.csv"), Path("results/sin_03.png"))
  #SimulationSinus.run(100, Path("results/sin_predictor_corrector.csv"), Path("results/sin_predictor_corrector.png"))

if __name__ == "__main__":
  main()