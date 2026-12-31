from tooldef import tool, iso_date

@tool
def stamp(days: int = 0) -> str:
    """The date `days` days ago, as YYYY-MM-DD."""
    return iso_date(days_ago=days)
