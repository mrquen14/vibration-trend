"""Robust upward-change detection for irregular vibration readings."""
import json
import math
import os
from pathlib import Path
from statistics import median


def quantile(values, fraction):
    ordered = sorted(values)
    return ordered[round(fraction * (len(ordered) - 1))]


def detect(times, values):
    log_values = [math.log(value) for value in values]
    ordered = sorted(log_values)
    # An isolated low mode represents the idle floor, not a downward change.
    upper_active_band = ordered[int(0.85 * len(ordered))]
    splits = [
        (ordered[i] - ordered[i - 1], i)
        for i in range(2, len(ordered) - 3)
        if ordered[i] < upper_active_band
    ]
    gap, split = max(splits, default=(0, 0))
    floor = (ordered[split] + ordered[split - 1]) / 2 if gap > 0.6 else -math.inf
    active = [(t, y) for t, y in zip(times, log_values) if y > floor]
    if len(active) < 15 or active[-1][0] - active[0][0] < 14:
        return "insufficient_data", None

    n = len(active)
    # Compress long streams by grouping near neighbors, preserving time gaps.
    if n > 420:
        width = math.ceil(n / 420)
        active = [
            (median(t for t, _ in block), median(y for _, y in block))
            for start in range(0, n, width)
            if (block := active[start:start + width])
        ]
    t, y = map(list, zip(*active))
    n = len(t)
    smooth = [median(y[max(0, i - 1):i + 2]) for i in range(n)]
    finish = quantile(smooth[max(0, n * 4 // 5):], 0.5)
    candidates = []
    tail = []
    for i in range(6, n - 1):
        if t[i - 1] - t[0] < 10:
            continue
        before = smooth[max(0, i - 24):i]
        base = median(before)
        noise = median(abs(v - base) for v in before)
        threshold = max(0.11, 2.6 * noise)
        onset = (t[i - 1] + t[i]) / 2
        initial = median(smooth[i:i + 3]) - base
        if initial < threshold:
            continue
        if smooth[i - 1] - base > threshold * 0.8:
            continue
        if n - i <= 5 and t[-1] - onset < 7 and n - i >= 2:
            tail.append(onset)
        if n - i < 7 or t[-1] - t[i] < 14:
            continue
        after = smooth[i:]
        peak = quantile(after, 0.9)
        level = median(after)
        if peak - base < 0.16:
            continue
        if peak - finish > max(0.19, (peak - base) * 0.36) and initial > 0.16:
            label, strength = "spike_recovery", peak - base
        elif finish - median(after[:max(3, len(after) // 3)]) > max(0.18, (finish - base) * 0.28):
            label, strength = "sustained_rise", finish - base
        elif finish - base > max(0.15, 2.8 * noise) and level - base > 0.12:
            label, strength = "step_stable", finish - base
        else:
            continue
        candidates.append((strength - 0.35 * noise, i, label, onset))
    transients = [candidate for candidate in candidates if candidate[2] == "spike_recovery"]
    if transients:
        peak_strength = max(candidate[0] for candidate in transients)
        if peak_strength >= 0.35:
            candidates = transients
    if candidates:
        top = max(c[0] for c in candidates)
        _, _, label, onset = min((c for c in candidates if c[0] >= top * 0.87), key=lambda c: c[1])
        return label, onset
    return ("insufficient_data", None) if tail else ("no_change", None)


def main():
    source = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    output = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    output.mkdir(parents=True, exist_ok=True)
    for path in sorted(source.glob("*.in")):
        data = json.loads(path.read_text(encoding="utf-8"))
        label, onset = detect(data["timestamps"], data["values"])
        answer = {"label": label, "onset_time": onset}
        (output / path.with_suffix(".out").name).write_text(json.dumps(answer) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
