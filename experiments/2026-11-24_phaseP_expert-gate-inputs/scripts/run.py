"""Capture Expert gate_proj operands during a quantized LIBERO Goal rollout."""
from pathlib import Path
import sys

EXPERIMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENT.parents[1] / 'src'))

from vla_tcs2.stats.bg_experiment import main

if __name__ == '__main__':
    main(EXPERIMENT, 'expert-capture')
