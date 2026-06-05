"""Seed the prediction log with demo data so the dashboard's
Last-10-days and investment sections are populated on first view.
Generates realistic ~63% directional accuracy across 10 days."""
import sys; sys.path.insert(0, "src")
import tracker, os, random, datetime as dt
random.seed(7)
if os.path.exists("data/predictions_log.csv"):
    os.remove("data/predictions_log.csv")
today = dt.date(2026, 6, 5)
indices = {"DOW": 51500, "S&P 500": 7580, "Nasdaq-100": 30400}
for back in range(10, 0, -1):
    day = (today - dt.timedelta(days=back)).strftime("%Y-%m-%d")
    for idx, lvl in indices.items():
        prev = lvl * (1 + random.uniform(-0.01, 0.01))
        for label in ["11:00 AM ET", "12:00 PM ET", "4:00 PM ET"]:
            move = random.uniform(-0.008, 0.008) * prev
            pred = prev + move
            tracker.log_prediction(idx, label, round(prev, 2), round(pred, 2), trade_date=day)
            correct = random.random() < 0.63
            sign = 1 if pred >= prev else -1
            if not correct:
                sign *= -1
            actual = prev + sign * abs(move) * random.uniform(0.6, 1.4)
            tracker.update_actual(idx, label, round(actual, 2), trade_date=day)
print("Seeded:", len(tracker.load_log()), "rows")
print(tracker.last_n_days_summary(10).to_string(index=False))
