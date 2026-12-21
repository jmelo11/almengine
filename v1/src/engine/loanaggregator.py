"""Group contracts into the opening loan book."""

from bisect import bisect_left, bisect_right

import numpy as np
from dateutil.relativedelta import relativedelta

from almengine.instrument.loan import Loan
from almengine.instrument.loanbook import Cohort, LoanBook
from almengine.instrument.paymentstream import PaymentStream
from almengine.timegrid import TimeGrid


class LoanAggregator:
    """Build the opening loan book from the contractual schedules and known coupons."""

    def __init__(self, time_grid: TimeGrid):
        self.time_grid = time_grid
        self.edges = np.array(
            [d.toordinal() for d in [time_grid.start_date, *time_grid.bucket_dates]]
        )

    def aggregate(self, loans: list[Loan], name: str = "Loan book") -> LoanBook:
        """Build one row per cohort in order of first appearance."""
        if len({loan.identifier for loan in loans}) != len(loans):
            raise ValueError("Loan identifiers must be unique.")

        groups = {}
        for loan in loans:
            key = loan.key(self.time_grid.start_date)
            groups.setdefault(key, []).append(loan)

        cohorts = {key: self._cohort(key, members) for key, members in groups.items()}
        return LoanBook(name, self.time_grid, cohorts)

    def _cohort(self, key, members: list[Loan]) -> Cohort:
        """Pool exact payment dates by fixing calendar and weight the coupons by accrual days."""
        as_of = self.time_grid.start_date
        bucket_ends = self.edges[1:]
        n_step = self.time_grid.n_step
        benchmark = np.zeros(n_step)
        premium = np.zeros(n_step)
        margin = np.zeros(n_step)
        total_weight = np.zeros(n_step)
        known_weight = np.zeros(n_step)
        client_rate = np.zeros(n_step)
        resets = {}
        streams_by_reset = {}
        reset_calendars = {}

        for loan in members:
            stream = loan.payment_stream
            first = bisect_right(stream.schedule, as_of)
            payment_dates = stream.schedule[first:]
            due = np.array([d.toordinal() for d in payment_dates])

            # Within a cohort the first reset determines the entire fixing calendar.
            # Keep each principal date even when several loans mature in the same month.
            reset = loan.next_reset(as_of)
            streams_by_reset.setdefault(reset, []).append(stream)

            boundaries = np.union1d(self.edges[self.edges < due[-1]], due)
            fixing_dates = []
            if reset is not None:
                interval = loan.rate_conditions.fixing_frequency
                calendar = reset_calendars.setdefault(reset, [reset])
                # Keep the first date beyond the last accrual as a stopping point.
                while calendar[-1] < loan.maturity_date:
                    calendar.append(reset + relativedelta(months=len(calendar) * interval))
                fixing_dates = calendar[: bisect_left(calendar, loan.maturity_date)]
            if fixing_dates:
                fixing_days = [d.toordinal() for d in fixing_dates]
                boundaries = np.union1d(boundaries, fixing_days)
            boundaries = boundaries[boundaries <= bucket_ends[-1]]
            start, end = boundaries[:-1], boundaries[1:]
            bucket = np.searchsorted(bucket_ends, end, side="left")
            # At a payment boundary the new balance earns the next day's interest.
            remaining_balances = stream.outstanding[first - 1 :]
            payments_made = np.searchsorted(due, start, side="right")
            balance = remaining_balances[payments_made]
            days = end - start
            weight = np.bincount(bucket, weights=balance * days, minlength=n_step)

            known = weight
            if fixing_dates:
                fixing = np.searchsorted(fixing_days, start, side="right") - 1
                observed = fixing < 0
                known = np.bincount(
                    bucket[observed], weights=(balance * days)[observed], minlength=n_step
                )
                for j in np.flatnonzero(~observed):
                    exposure = (bucket[j], fixing_dates[fixing[j]])
                    resets[exposure] = resets.get(exposure, 0.0) + balance[j] * days[j]

            rates = loan.rate_conditions
            spread = rates.client_rate - rates.benchmark_rate - rates.liquidity_premium
            client_rate += known * rates.client_rate
            total_weight += weight
            known_weight += known
            benchmark += known * rates.benchmark_rate
            margin += weight * spread
            premium += weight * rates.liquidity_premium

        streams = []
        for reset, contracts in streams_by_reset.items():
            fixing_dates = reset_calendars[reset][:-1] if reset is not None else []
            streams.append(PaymentStream.pool(contracts, as_of, fixing_dates))

        active = total_weight > 0
        np.divide(premium, total_weight, out=premium, where=active)
        np.divide(margin, total_weight, out=margin, where=active)
        np.divide(benchmark, known_weight, out=benchmark, where=known_weight > 0)
        np.divide(client_rate, known_weight, out=client_rate, where=known_weight > 0)
        for exposure, amount in resets.items():
            resets[exposure] = amount / total_weight[exposure[0]]
        np.divide(known_weight, total_weight, out=known_weight, where=active)
        return Cohort(
            key=key,
            loan_ids=tuple(loan.identifier for loan in members),
            rate_index=key.rate_index,
            streams=streams,
            principal_days=total_weight,
            benchmark_rate=benchmark,
            client_margin=margin,
            liquidity_premium=premium,
            known_rate_fraction=known_weight,
            reset_weights=resets,
            client_rate=client_rate,
        )
