from collections import defaultdict
from datetime import date
import numpy as np

from ..timegrid import TimeGrid
from ..instruments.loan import Loan
from .cohort import Cohort, CohortKey


class LoanCohortBuilder:
    def __init__(self, time_grid: TimeGrid, reset_steps: dict[str, list[int]]):
        self.time_grid = time_grid
        self.reset_steps = reset_steps

    def build(self, loans: list[Loan]) -> list[Cohort]:
        """
        Build cohorts from loans.
        Returns a list of Cohort objects.
        """
        groups = defaultdict(list)

        for loan in loans:
            key = CohortKey.from_loan(loan)
            groups[key].append(loan)

        return [self._build_cohort(key, group) for key, group in groups.items()]

    def _build_cohort(self, key: CohortKey, loans: list[Loan]) -> Cohort:
        """Build a single cohort."""
        dates = self.time_grid.bucket_dates

        N = len(loans)
        T = len(dates) - 1

        # Vectores (N,)
        principals = np.empty(N)
        spreads = np.empty(N)
        rates = np.empty(N)

        # Matrices (N, T)
        redemptions = np.zeros((N, T))
        weights = np.full((N, T), 1 / 12)
        reset_mask = np.zeros((N, T), dtype=bool)

        ids = {}

        for i, loan in enumerate(loans):
            ids[loan.loan_id] = i
            principals[i] = loan.principal
            rates[i] = loan.rate_conditions.client_rate

            redemptions[i, :] = bucket_into(
                loan.payment_stream.redemptions, loan.payment_stream.schedule, dates)

            if key.reset_details is not None:
                spreads[i] = loan.rate_conditions.client_spread
                periods = self.reset_steps[loan.loan_id]
                reset_mask[i, periods] = True
            else:
                spreads[i] = 0.0

        return Cohort(
            key=key,
            loan_ids=ids,
            principal=principals,
            spreads=spreads,
            coupon_rates=rates,
            redemptions=redemptions,
            year_fraction_weights=weights,
            reset_mask=reset_mask
        )


def bucket_into(arr: np.ndarray, arr_dates: list[date], bucket_dates: list[date]) -> np.ndarray:
    """Bucket values into the given dates."""
    n_buckets = len(bucket_dates) - 1
    idx = np.searchsorted(bucket_dates, arr_dates, side="left") - 1
    valid = (idx >= 0) & (idx < n_buckets)
    return np.bincount(idx[valid], weights=arr[valid], minlength=n_buckets)
