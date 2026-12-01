"""Profile all transformer GEMMs during one LIBERO episode."""
from pathlib import Path
import sys

experiment = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(experiment.parents[1] / 'src'))
from vla_tcs2.stats.bg_experiment import main

if __name__ == '__main__':
    main(experiment, 'block-profile')
