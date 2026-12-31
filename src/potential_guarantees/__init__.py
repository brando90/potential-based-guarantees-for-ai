"""Shared potential-based and individual-sequence online learning primitives.

Public modules:
- cover: Cover (1965) potential-function predictors, Lipschitz/expectation checks, and piecewise Cover.
- ewa: Hedge, mixable/exp-concave EWA, and fixed-share/discounted Hedge.
- betting_cs: Waudby-Smith & Ramdas (2024) anytime-valid betting confidence sequences (with and without replacement).
- bandits: Exp3, Inverse Gap Weighting (IGW / SquareCB), and exact hypergeometric equalizer bounds.
"""

from .bandits import Exp3, IGW, igw_probabilities, minimax_equalizer_miss_prob
from .betting_cs import (
    BettingCSResult,
    hoeffding_anytime_cs,
    wsr_betting_cs,
    wsr_wor_betting_cs,
)
from .cover import (
    CoverRunResult,
    cover_expectation_floor,
    cover_lipschitz_check,
    cover_symmetric_potential_table,
    piecewise_cover_symmetric,
    run_cover_symmetric,
)
from .ewa import DiscountedHedge, Hedge, MixableEWA
from .potentialbench_eval import (
    ALLOWED_AXIOMS,
    FORBIDDEN_SUBMISSION_TOKENS,
    POTENTIALBENCH_TASKS,
    SPECS_ONLY_HEADER,
    evaluate_potentialbench_task,
    kernel_axiom_check_snippet,
    run_lean_snippet,
    strip_lean_comments,
    wilson_ci,
)
from .score_pb60 import is_lean_timeout, score_pb60

__all__ = [
    "BettingCSResult",
    "CoverRunResult",
    "DiscountedHedge",
    "Exp3",
    "Hedge",
    "IGW",
    "MixableEWA",
    "cover_expectation_floor",
    "cover_lipschitz_check",
    "cover_symmetric_potential_table",
    "hoeffding_anytime_cs",
    "igw_probabilities",
    "minimax_equalizer_miss_prob",
    "piecewise_cover_symmetric",
    "run_cover_symmetric",
    "wsr_betting_cs",
    "wsr_wor_betting_cs",
    "is_lean_timeout",
    "score_pb60",
]
