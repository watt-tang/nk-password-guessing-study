"""Run the A Markov N-gram model on the official eight course scenarios."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.markov_ngram.evaluate import main


if __name__ == "__main__":
    main()
