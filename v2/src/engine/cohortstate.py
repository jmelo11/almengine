from dataclasses import dataclass
import numpy as np
from .cohort import Cohort


@dataclass
class CohortState:
    t: int
    outstanding: np.ndarray  # (N, S)
    coupon_rates: np.ndarray # (N, S)
    redemptions: np.ndarray  # (N, S)

    @staticmethod
    def from_cohort(cohort: Cohort, n_scenarios: int) -> "CohortState":
        outstanding = cohort.principal[:, None] * np.ones((1, n_scenarios))
        coupon_rates = cohort.coupon_rates[:, None] * np.ones((1, n_scenarios))
        redemptions = cohort.redemptions[:, :1] * np.ones((1, n_scenarios))
        return CohortState(
            t=0,
            outstanding=outstanding,
            coupon_rates=coupon_rates,
            redemptions=redemptions
        )
