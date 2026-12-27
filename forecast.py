"""Predict a restaurant's busy hours for the next 7 days. Standard library only."""
import csv, math, random
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA, OUT = HERE / "orders.csv", HERE / "results.txt"
OPEN_HOURS = range(10, 23)          # 10:00 to 22:59
START, WEEKS = date(2026, 11, 2), 8 # Monday; ends Sunday 27 Dec 2026
DECAY = 0.8                         # each older week counts 80% as much (fixed, not tuned)


def poisson(rng, lam):
    limit, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


def make_data(seed=42):
    """Synthetic orders: lunch and dinner peaks, busier weekends, random noise."""
    rng, rows = random.Random(seed), []
    day_factor = [0.8, 0.85, 0.9, 1.0, 1.25, 1.5, 1.4]  # Mon..Sun
    for i in range(WEEKS * 7):
        day = START + timedelta(i)
        mood = rng.uniform(0.85, 1.15)                  # good and bad days
        for h in OPEN_HOURS:
            base = 2 + 11 * math.exp(-(h - 13) ** 2 / 2) + 15 * math.exp(-(h - 20) ** 2 / 2.5)
            for _ in range(poisson(rng, base * day_factor[day.weekday()] * mood)):
                rows.append(datetime(day.year, day.month, day.day, h, rng.randrange(60)))
    with DATA.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["order_id", "ordered_at"])
        w.writerows((n, t.isoformat(sep=" ")) for n, t in enumerate(sorted(rows), 1))


def load():
    """Return {(date, hour): orders}."""
    with DATA.open() as f:
        times = (datetime.fromisoformat(r["ordered_at"]) for r in csv.DictReader(f))
        return Counter((t.date(), t.hour) for t in times)


def predict(counts, history_days, target):
    """Recency-weighted average of the same weekday and hour."""
    same = [d for d in history_days if d.weekday() == target.weekday()]
    weights = [DECAY ** ((target - d).days // 7 - 1) for d in same]
    return {h: sum(w * counts[d, h] for w, d in zip(weights, same)) / sum(weights)
            for h in OPEN_HOURS}


def baseline(counts, history_days, target):
    """Simple comparison: same hour averaged over all days, ignoring weekday."""
    return {h: sum(counts[d, h] for d in history_days) / len(history_days) for h in OPEN_HOURS}


def busy_threshold(counts, history_days):
    """Busy = at or above the 75th percentile of past open hours."""
    values = sorted(counts[d, h] for d in history_days for h in OPEN_HOURS)
    return values[int(0.75 * len(values))]


def backtest(counts, days, model, test_weeks=3):
    """Walk forward: forecast each of the last weeks using only earlier days."""
    errors, total, tp, fp, fn = [], 0, 0, 0, 0
    for k in range(test_weeks, 0, -1):
        cut = len(days) - 7 * k
        history, test = days[:cut], days[cut:cut + 7]
        limit = busy_threshold(counts, history)
        for d in test:
            for h, guess in model(counts, history, d).items():
                actual = counts[d, h]
                errors.append(abs(guess - actual))
                total += actual
                said, was = guess >= limit, actual >= limit
                tp += said and was
                fp += said and not was
                fn += was and not said
    return {"mae": sum(errors) / len(errors),
            "wape": 100 * sum(errors) / total,
            "precision": 100 * tp / max(tp + fp, 1),
            "recall": 100 * tp / max(tp + fn, 1)}


def main():
    if not DATA.exists():
        make_data()
    counts = load()
    first, last = min(d for d, _ in counts), max(d for d, _ in counts)
    days = [first + timedelta(i) for i in range((last - first).days + 1)]
    if len(days) < 35:
        raise SystemExit("Need at least 5 weeks: 4 to learn from and 1 to test.")

    lines = [f"Data: {sum(counts.values())} orders, {first} to {last}", "",
             "TEST on 3 unseen weeks (each forecast uses only earlier days)",
             f"{'model':<22}{'MAE/hour':>9}{'WAPE':>8}{'busy precision':>16}{'busy recall':>13}"]
    for name, model in [("weekday + hour", predict), ("baseline: hour only", baseline)]:
        r = backtest(counts, days, model, min(3, len(days) // 7 - 4))
        lines.append(f"{name:<22}{r['mae']:>9.2f}{r['wape']:>7.1f}%{r['precision']:>15.1f}%{r['recall']:>12.1f}%")

    limit = busy_threshold(counts, days)
    lines += ["", f"FORECAST for the next 7 days (busy = {limit}+ orders in an hour)"]
    for i in range(1, 8):
        d = last + timedelta(i)
        p = predict(counts, days, d)
        busy = [f"{h:02d}:00 (~{p[h]:.0f})" for h in OPEN_HOURS if p[h] >= limit]
        lines.append(f"{d:%a %d %b}: " + (", ".join(busy) or "no busy hours"))

    text = "\n".join(lines)
    print(text)
    OUT.write_text(text + "\n")


if __name__ == "__main__":
    main()
