"""How many images does each person have, per gesture? Read from the HaGRID annotations.

Usage: python hagrid_stats.py <annotations folder> <output json>

T.S: need this before deciding how to build the simulated "students". If each
person has only 1-2 pictures per gesture we cannot train one model per person.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def quantiles(values, qs=(0.1, 0.25, 0.5, 0.75, 0.9, 0.99)):
    v = sorted(values)
    if not v:
        return {}
    return {str(q): v[min(len(v) - 1, int(q * len(v)))] for q in qs} | {"max": v[-1], "n": len(v)}


def main(folder, out):
    folder = Path(folder)
    files = sorted(folder.rglob("*.json"))
    per_user = Counter()                       # images per person, all gestures
    per_user_class = Counter()                 # images per (person, gesture)
    per_class = Counter()
    classes_per_user = defaultdict(set)
    hands_per_image = Counter()
    extra_no_gesture = 0
    with_landmarks = 0
    splits = Counter()
    example = None
    for f in files:
        gesture = f.stem
        split = f.parent.name
        data = json.loads(f.read_text(encoding="utf-8"))
        for name, a in data.items():
            if example is None:
                example = {"file": str(f.relative_to(folder)), "image": name,
                           "keys": sorted(a.keys()),
                           "sample": {k: (v if k != "hand_landmarks" else "...") for k, v in a.items()}}
            uid = a.get("user_id")
            per_user[uid] += 1
            per_user_class[(uid, gesture)] += 1
            per_class[gesture] += 1
            classes_per_user[uid].add(gesture)
            labels = a.get("labels") or []
            hands_per_image[len(labels)] += 1
            if "no_gesture" in labels and gesture != "no_gesture":
                extra_no_gesture += 1
            if a.get("hand_landmarks"):
                with_landmarks += 1
            splits[split] += 1
        print(f"  {split}/{gesture}: {len(data):,} images", flush=True)

    counts_uc = list(per_user_class.values())
    result = {
        "json_files": len(files),
        "images": sum(per_class.values()),
        "persons": len(per_user),
        "classes": dict(sorted(per_class.items())),
        "splits": dict(splits),
        "images_per_person": quantiles(list(per_user.values())),
        "gestures_per_person": quantiles([len(s) for s in classes_per_user.values()]),
        "images_per_person_per_gesture": quantiles(counts_uc),
        "person_gesture_pairs_with_at_least": {str(k): sum(c >= k for c in counts_uc)
                                               for k in (1, 2, 3, 5, 10, 20, 50)},
        "persons_with_at_least_images": {str(k): sum(c >= k for c in per_user.values())
                                         for k in (10, 20, 50, 100, 200, 500)},
        "hands_per_image": {str(k): v for k, v in sorted(hands_per_image.items())},
        "images_with_second_hand_no_gesture": extra_no_gesture,
        "images_with_landmarks": with_landmarks,
        "example": example,
    }
    # the 40 persons with most images, with their counts per gesture
    top = []
    for uid, n in per_user.most_common(40):
        top.append({"user": uid, "images": n,
                    "per_gesture": {g: per_user_class[(uid, g)] for g in sorted(classes_per_user[uid])}})
    result["top_persons"] = top
    Path(out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("top_persons", "example", "classes")}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
