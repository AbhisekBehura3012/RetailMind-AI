RECORDS = [
    {"station": "Grove", "bike_type": "classic", "minutes": 12, "tags": ("commute", "morning")},
    {"station": "Grove", "bike_type": "electric", "minutes": 8, "tags": ("commute", "rain")},
    {"station": "Harbor", "bike_type": "electric", "minutes": 25, "tags": ("leisure", "weekend")},
    {"station": "Harbor", "bike_type": "classic", "minutes": 18, "tags": ("leisure",)},
    {"station": "Central", "bike_type": "classic", "minutes": 10, "tags": ("commute", "express")},
]

if __name__ == "__main__":
    print(f"Loaded {len(RECORDS)} telemetry records.")
