"""PSV-LCD loop closure detection: Python interface to the C++ code of psv_bev_loop.

The four steps of the pipeline, as in the command-line tools:

    extract_sequence(...)   psv_extract
    train_vocabulary(...)   psv_train_vocab
    evaluate_sequence(...)  psv_eval
    score_run(...)          psv_score

and their building blocks: Params, ExtractedSequence, Detector, detect_loops, score_detections,
open_scan_source, KeyframeBuilder. See docs/python.md.
"""

from ._core import *  # noqa: F401,F403
from ._core import tools_version

__version__ = "0.1.0"
