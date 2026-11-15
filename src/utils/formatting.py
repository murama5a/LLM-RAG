from datetime import datetime


def format_datetime(date: datetime) -> str:
    return date.isoformat().replace("+00:00", "Z")
