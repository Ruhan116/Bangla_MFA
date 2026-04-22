import json
from collections import Counter

data_path = "train.json"

with open(data_path, "r", encoding="utf-8") as f:
    data = json.load(f)

region_counts = Counter(entry["region"] for entry in data)

print(f"Total entries: {len(data)}\n")
print(f"{'Region':<25} {'Count':>8}")
print("-" * 35)
for region, count in sorted(region_counts.items(), key=lambda x: -x[1]):
    print(f"{region:<25} {count:>8}")
