from dataset import RECORDS
from solution import (
    rides_per_station,
    stations_with_type,
    collect_tags,
    count_matching,
    StationLedger,
)


def test_all():
    assert rides_per_station(RECORDS) == {"Grove": 2, "Harbor": 2, "Central": 1}
    assert stations_with_type(RECORDS, "electric") == {"Grove", "Harbor"}
    assert collect_tags() == set()
    assert collect_tags(RECORDS[:2], RECORDS[2:]) == {"commute", "morning", "rain", "leisure", "weekend", "express"}
    assert count_matching(RECORDS) == 5
    assert count_matching(RECORDS, station="Grove", bike_type="electric") == 1

    ledger = StationLedger("Grove")
    assert ledger.average_minutes() == 0.0
    ledger.add_ride(12, "classic")
    ledger.add_ride(8, "electric")
    assert ledger.ride_count() == 2
    assert ledger.total_minutes() == 20
    assert ledger.average_minutes() == 10.0
    assert repr(ledger) == "StationLedger(name='Grove', rides=2, minutes=20)"
    print("All assertions passed!")


if __name__ == "__main__":
    test_all()
