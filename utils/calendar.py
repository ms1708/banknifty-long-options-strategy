"""Bank Nifty monthly expiry calendar utilities.

Bank Nifty monthly options expire on the **last Tuesday** of the expiry month
(as per current NSE rules after weekly discontinuation).
"""
from datetime import date, timedelta
import calendar
from typing import List


def last_tuesday_of_month(year: int, month: int) -> date:
    """Return the last Tuesday date in the given year and month."""
    # Last day of month
    last_day = calendar.monthrange(year, month)[1]
    d = date(year, month, last_day)
    # weekday(): Monday=0 ... Sunday=6. Tuesday = 1
    days_back = (d.weekday() - 1) % 7
    return d - timedelta(days=days_back)


def get_monthly_expiries(start: date, end: date) -> List[date]:
    """Generate list of Bank Nifty monthly expiry dates (last Tuesdays) between start and end (inclusive)."""
    expiries: List[date] = []
    current = date(start.year, start.month, 1)

    while current <= end:
        exp = last_tuesday_of_month(current.year, current.month)
        if start <= exp <= end:
            expiries.append(exp)
        # Move to next month
        if current.month == 12:
            current = date(current.year + 1, 1, 1)
        else:
            current = date(current.year, current.month + 1, 1)

    return expiries


def get_entry_date(expiry: date, days_before: int) -> date:
    """Simple calendar days before (not trading days). Good enough for most monthly planning."""
    return expiry - timedelta(days=days_before)
