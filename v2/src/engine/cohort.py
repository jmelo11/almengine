"""Contractual and simulated loan books grouped by loan terms."""

from dataclasses import dataclass
import numpy as np

from ..conventions import RateType, Frequency, Source
from ..instruments.loan import ResetDetails, Loan


@dataclass(frozen=True)
class CohortKey:
    """
        The cohort key is used to group loans with similar terms.
    """
    rate_type: RateType
    reset_details: ResetDetails
    payment_frequency: Frequency
    source: Source

    @staticmethod
    def from_loan(loan: Loan) -> "CohortKey":
        return CohortKey(
            rate_type=loan.rate_conditions.rate_type,
            reset_details=loan.rate_conditions.reset_details,
            payment_frequency=loan.payment_frequency,
            source=loan.source
        )

# N: number of loans
# T: number of time steps
# S: number of paths
@dataclass
class Cohort:
    key: CohortKey
    loan_ids: dict[str, int]

    # Initial conditions
    principal: np.ndarray               # (N,)
    coupon_rates: np.ndarray            # (N,)
    spreads: np.ndarray                 # (N,)

    # Contractual schedules
    redemptions: np.ndarray             # (N, T)
    yf_before_payment: np.ndarray       # (N, T)
    yf_after_payment: np.ndarray        # (N, T)
    reset_mask: np.ndarray              # (N, T)

    @property
    def n_loans(self) -> int:
        return self.principal.shape[0]

    @property
    def n_steps(self) -> int:
        return self.redemptions.shape[1]

    def loan_principal(self, id: str) -> float:
        return self.principal[self.loan_ids[id]]

    def loan_redemptions(self, id: str) -> np.ndarray:
        return self.redemptions[self.loan_ids[id]]

    def contractual_outstanding(self) -> np.ndarray:
        return np.concatenate([self.principal[:, None],
                               self.principal[:, None] - np.cumsum(self.redemptions, axis=1)],
                              axis=1)


