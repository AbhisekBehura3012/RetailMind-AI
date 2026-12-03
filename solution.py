from dataset import RECORDS


def rides_per_station(records: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        station = record["station"]
        counts[station] = counts.get(station, 0) + 1
    return counts


def stations_with_type(records: list[dict], bike_type: str) -> set[str]:
    return {
        record["station"]
        for record in records
        if record.get("bike_type") == bike_type
    }


def collect_tags(*record_lists: list[dict]) -> set[str]:
    tags: set[str] = set()
    for record_list in record_lists:
        for record in record_list:
            tags.update(record.get("tags", ()))
    return tags


def count_matching(records: list[dict], **filters) -> int:
    if not filters:
        return len(records)
    return sum(
        1
        for record in records
        if all(record.get(field) == value for field, value in filters.items())
    )


class StationLedger:
    def __init__(self, name: str) -> None:
        self.name = name
        self._rides: list[tuple[int | float, str]] = []

    def add_ride(self, minutes: int | float, bike_type: str) -> None:
        self._rides.append((minutes, bike_type))

    def ride_count(self) -> int:
        return len(self._rides)

    def total_minutes(self) -> int | float:
        return sum(minutes for minutes, _ in self._rides)

    def average_minutes(self) -> float:
        if not self._rides:
            return 0.0
        return round(self.total_minutes() / len(self._rides), 2)

    def __repr__(self) -> str:
        return (
            f"StationLedger(name={self.name!r}, "
            f"rides={self.ride_count()}, "
            f"minutes={self.total_minutes()})"
        )
