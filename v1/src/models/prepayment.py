"""Annual conditional prepayments and principal survival."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from almengine.instrument.loanbook import LoanBook


class PrepaymentFunction(ABC):
    """Convert annual CPR to a rate per time step and apply it to a repayment schedule."""

    @abstractmethod
    def cpr(self, book: LoanBook, *args, **kwargs) -> np.ndarray:
        """Return the annual conditional prepayment rates as decimals."""
        ...

    @staticmethod
    def smm(cpr: np.ndarray, dt: float) -> np.ndarray:
        """Convert annual CPR to a prepayment fraction for a period of dt years."""
        if np.ma.is_masked(cpr) or not np.all((cpr >= 0) & (cpr <= 1)):
            raise ValueError("CPR values must be present and in [0, 1].")
        return 1 - (1 - cpr.astype(float, copy=False)) ** dt

    def period_rates(self, book: LoanBook, *args, **kwargs) -> np.ndarray:
        """Convert CPR to regular period rates on the loan grid or remaining funding dates."""
        n_step = (
            len(kwargs["forecast_dates"]) if "forecast_dates" in kwargs else book.time_grid.n_step
        )
        cpr = self.cpr(book, *args, **kwargs)

        # Reject mismatched scenarios before NumPy can broadcast them.
        if not isinstance(cpr, np.ndarray) or cpr.dtype.kind not in "iuf":
            raise TypeError("CPR must be a real numeric NumPy array.")
        if cpr.ndim != 2 or not len(cpr) or cpr.shape[1] != n_step:
            raise ValueError(f"Expected CPR shape (n_sim, {n_step}), got {cpr.shape}.")
        if "shape" in kwargs and cpr.shape != kwargs["shape"]:
            raise ValueError(f"Expected CPR shape {kwargs['shape']}, got {cpr.shape}.")

        return self.smm(cpr, book.time_grid.dt)

    @staticmethod
    def survival(smm: np.ndarray, issue: int = 0) -> np.ndarray:
        """Fraction remaining after prepayment, starting at one on the issue date."""
        survival = np.ones((len(smm), smm.shape[1] + 1))
        survival[:, issue + 1 :] = np.cumprod(1 - smm[:, issue:], axis=1)
        return survival

    @staticmethod
    def apply_schedule(opening, redemptions, smm):
        """Apply earlier prepayments to the schedule and this period's rate to remaining principal.

        Each row is a scenario. The first column is the first eligible period.
        Survival includes the initial balance and every close, so the final
        column also gives the fraction still requiring funding at the horizon.
        """
        survival = PrepaymentFunction.survival(smm)
        opening = opening * survival[:, :-1]
        redemptions = redemptions * survival[:, :-1]
        prepayments = (opening - redemptions) * smm
        return opening, redemptions, prepayments, survival

    def apply_prepayment(self, book: LoanBook, *args, **kwargs) -> tuple[np.ndarray, np.ndarray]:
        """Return total prepayments and closing outstanding on the contractual book."""
        smm = self.period_rates(book, *args, **kwargs)
        opening = book.outstanding.sum(axis=0)
        redemptions = book.redemptions.sum(axis=0)
        opening, redemptions, prepayments, _ = self.apply_schedule(opening, redemptions, smm)
        return prepayments, opening - redemptions - prepayments


@dataclass
class ConstantPrepaymentFunction(PrepaymentFunction):
    """Apply the same annual CPR to every scenario and period."""

    const_cpr: float

    def cpr(self, book: LoanBook, *, shape: tuple[int, int], **kwargs) -> np.ndarray:
        """Build a constant CPR path for each scenario."""
        return np.full(shape, self.const_cpr)
