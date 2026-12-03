"""Run the chipds Phase Q protocol for one π₀.₅ mixed-precision Goal episode."""
from pathlib import Path

from vla_tcs2.stats.bg_experiment import main


if __name__ == '__main__':
    main(Path(__file__).resolve().parent, 'pi05-block-profile')
