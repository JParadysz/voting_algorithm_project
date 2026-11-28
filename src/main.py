from pathlib import Path
import numpy as np
from simulation.presets import SimulationTemperature, SimulationSinus

def main():
  SimulationSinus.run(100, Path("results/out_sin.csv"), Path("results/out_sin.png"))

if __name__ == "__main__":
  main()