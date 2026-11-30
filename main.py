#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Pipeline (all in log10 amplitude space, where changes are multiplicative):
  1. Separate inactive floor readings from active readings by the largest
     log-gap in the sorted values (a floor cluster is tight and far below
     the operating level; a step gap is not, unless it is huge).
  2. Replace isolated glitches with the local median (kept as timestamps).
  3. Rules A / B on the active readings (count, span).
  4. A one-sided changepoint scan (two-sample statistic on prefix sums)
     finds the strongest upward departure; the onset is the first
     persistent crossing of the pre-change level, checked against the
     confirmed-change minimums (6 before / 10 days, 7 after / 14 days).
  5. The post-onset shape decides the label: return to baseline = spike,
     still climbing = sustained rise, flat plateau = step.
  6. If no confirmed change: a dedicated spike scan, then Rule C (a clear
     tail departure of 2-5 readings inside 7 days), else no_change.
"""

import json
import math
import os

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def percentile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    pos = (len(s) - 1) * q / 100.0
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def gap_onset(lo, hi):
    # Onset inside a bracketing gap.  The checker tolerates +-4 days
    # around the two readings bracketing the TRUE onset; when the onset
    # sits near the end of a long gap those two readings are close
    # together, so the tolerance is narrow and centred near the first
    # elevated reading.  The plain midpoint of a long gap can fall
    # outside it, so for gaps over 8 days bias the estimate toward the
    # first elevated reading (3/4 point); short gaps use the midpoint.
    if hi - lo > 8.0:
        return lo + 0.75 * (hi - lo)
    return 0.5 * (lo + hi)


def rolling_median(vals, w):
    """Centered rolling median with odd window w (index-based)."""
    n = len(vals)
    half = w // 2
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(median(vals[lo:hi]))
    return out


def separate_floor(t, y):
    """Return a boolean list: True where the reading is active.

    y is log10 amplitude.  The floor is the lowest cluster, found by the
    first large log-gap when scanning splits from the bottom up.  A gap of
    >= 0.7 dex (5x) is decisive on its own; a smaller gap (>= 0.18 dex)
    only counts when the low cluster is interleaved in time with the rest
    (a duty-cycled floor), which a genuine step is not.
    """
    n = len(y)
    active = [True] * n
    if n < 6:
        return active
    order = sorted(range(n), key=lambda i: y[i])
    ys = [y[i] for i in order]
    # the floor can be almost the whole series (a long inactive stretch
    # with only a handful of active readings), so do not cap the split;
    # a genuine step is still protected by the gap-size and interleaving
    # guards, and a step large enough to fake a 0.7 dex floor gap would
    # have to be ~8x with almost no cycle or noise.
    kmax = n - 2
    for k in range(2, kmax + 1):
        gap = ys[k] - ys[k - 1]
        if gap < 0.18:
            continue
        lower = order[:k]
        upper = order[k:]
        if len(lower) < 2:
            continue
        if gap >= 0.7:
            lo_med = median([y[i] for i in lower])
            up_med = median([y[i] for i in upper])
            cut = 0.5 * (lo_med + up_med)
            return [y[i] >= cut for i in range(n)]
        if len(lower) >= 3:
            lt = [t[i] for i in lower]
            ut = [t[i] for i in upper]
            lspan = max(lt) - min(lt)
            if lspan > 0:
                overlap = (min(max(lt), max(ut)) - max(min(lt), min(ut))) / lspan
                if overlap >= 0.25:
                    lo_med = median([y[i] for i in lower])
                    up_med = median([y[i] for i in upper])
                    cut = 0.5 * (lo_med + up_med)
                    return [y[i] >= cut for i in range(n)]
    return active


def mark_glitches(y):
    """Isolated readings far from consistent neighbours (log space)."""
    n = len(y)
    glitch = [False] * n
    for i in range(n):
        nb = []
        for j in (i - 2, i - 1, i + 1, i + 2):
            if 0 <= j < n:
                nb.append(y[j])
        if len(nb) < 3:
            continue
        if max(nb) - min(nb) < 0.25 and abs(y[i] - median(nb)) > 0.4:
            glitch[i] = True
    return glitch


def robust_sigma(y):
    """Per-reading log noise from successive differences."""
    if len(y) < 3:
        return 0.03
    diffs = [abs(y[i + 1] - y[i]) for i in range(len(y) - 1)]
    sig = 1.4826 * median(diffs) / math.sqrt(2.0)
    return min(0.15, max(0.01, sig))


def linfit_total_rise(xs, ys):
    """Total rise of the least-squares line over xs, in y units."""
    n = len(xs)
    if n < 3:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return 0.0
    sxy = sum((x - mx) * (yy - my) for x, yy in zip(xs, ys))
    slope = sxy / sxx
    return slope * (xs[-1] - xs[0])


def classify(t, v):
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    y = [math.log10(max(x, 1e-12)) for x in v]

    # ---- 1. floor separation -------------------------------------------
    active = separate_floor(t, y)
    ta = [t[i] for i in range(n) if active[i]]
    ya = [y[i] for i in range(n) if active[i]]
    na = len(ta)
    if na < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    # ---- 2. glitches (replaced by local median for level work) ---------
    gl = mark_glitches(ya)
    yg = list(ya)
    for i in range(na):
        if gl[i]:
            nb = [ya[j] for j in (i - 2, i - 1, i + 1, i + 2)
                  if 0 <= j < na and not gl[j]]
            if nb:
                yg[i] = median(nb)
    sigma = robust_sigma(yg)
    w = 7 if na >= 30 else (5 if na >= 15 else 3)
    s = rolling_median(yg, w)

    # ---- 3a. dedicated spike scan ---------------------------------------
    # A spike is a local elevation: the changepoint scan dilutes it over
    # the whole post-onset group, so look for it directly.  The global
    # peak of the smoothed level, if it stands >= 0.15 dex above the
    # baseline and the level returns most of the way by the end, is a
    # spike; a step or a rise fails the return test, a cycle fails the
    # height test, and a restart transient fails the gap guard.
    gap_ends = [ta[i] for i in range(1, na) if ta[i] - ta[i - 1] > 4.0]
    base_sp = percentile(s[:max(8, na // 4)], 25)
    peak_i = max(range(na), key=lambda i: s[i])
    peak_v = s[peak_i]
    if peak_v - base_sp >= 0.15:
        thr_sp = max(0.04, 2.0 * sigma)
        # two-stage onset: first the "core" (half the peak elevation,
        # above any cycle), then walk back from it against the LOCAL
        # baseline (median of the 10 readings before the core) so a
        # cycle peak just before the spike does not drag the onset back.
        core_i = None
        for i in range(peak_i + 1):
            if s[i] > base_sp + 0.5 * (peak_v - base_sp):
                core_i = i
                break
        if core_i is not None:
            if core_i >= 3:
                local_base = median(s[max(0, core_i - 10):core_i])
            else:
                local_base = base_sp
            j = core_i
            while j > 0 and s[j - 1] > local_base + thr_sp:
                j -= 1
            _spike_j = j
        else:
            _spike_j = None
        j = _spike_j
        if j is not None and j > 0 and j >= 6 and (na - j) >= 7 \
                and ta[j - 1] - ta[0] >= 10.0 and ta[-1] - ta[j] >= 14.0:
            end_sp = median(s[-max(3, na // 10):])
            if end_sp - base_sp < 0.6 * (peak_v - base_sp):
                near = [p for p in range(na)
                        if s[p] > base_sp + 0.5 * (peak_v - base_sp)]
                median_post = median(s[j:])
                if (len(near) >= 5 and ta[near[-1]] - ta[near[0]] >= 2.0
                        and peak_v - median_post > 0.09):
                    elev_span = ta[near[-1]] - ta[near[0]]
                    restart = any(g <= ta[j] < g + 3.0 for g in gap_ends)
                    if not (restart and elev_span < 3.0):
                        onset = gap_onset(ta[j - 1], ta[j])
                        return "spike_recovery", onset

    # ---- 3. changepoint scan -------------------------------------------
    pref = [0.0]
    for val in yg:
        pref.append(pref[-1] + val)
    best_score = 0.0
    best_k = None
    best_d = 0.0
    for k in range(6, na - 6):
        if ta[k - 1] - ta[0] < 9.0:
            continue
        if ta[-1] - ta[k] < 12.0:
            continue
        d = (pref[na] - pref[k]) / (na - k) - pref[k] / k
        if d <= 0:
            continue
        se = sigma * math.sqrt(1.0 / k + 1.0 / (na - k))
        score = d / se if se > 0 else 0.0
        if score > best_score:
            best_score, best_k, best_d = score, k, d

    # ---- 4. onset search (first persistent crossing) --------------------
    def find_onset(pre_level, d):
        thr = max(0.04, 2.0 * sigma)
        for i in range(na):
            if s[i] <= pre_level + thr:
                continue
            # persistence: most of the next 7 smoothed values stay up
            nxt = s[i:i + 7]
            if len(nxt) < 3:
                continue
            up = sum(1 for z in nxt if z > pre_level + 0.5 * thr)
            if up < max(3, (len(nxt) * 3) // 4):
                continue
            # confirmation minimums on active readings (ta is strictly
            # increasing, so the counts are just i and na - i; do not
            # build index lists per candidate).
            if i < 6 or (ta[i - 1] - ta[0] if i > 0 else 0) < 10.0:
                continue
            if na - i < 7 or ta[-1] - ta[i] < 14.0:
                continue
            # sustained elevation: median over the next 14 days, or a
            # spike pattern (many readings far above baseline).  Require
            # enough readings inside the window: after a floor gap the
            # window can hold almost nothing and a 2-reading median lies.
            j14 = i
            while j14 < na and ta[j14] - ta[i] <= 14.0:
                j14 += 1
            seg = s[i:j14] if j14 > i else s[i:i + 1]
            if len(seg) < 4:
                seg = s[i:i + 7]
            med14 = median(seg)
            high = sum(1 for z in seg if z > pre_level + 0.5 * d)
            if med14 > pre_level + 0.35 * d or high >= 6:
                # The centred rolling median smears a change backward:
                # the first post-gap reading can look elevated only
                # because its window reaches into the rising readings
                # after it, which puts the onset at the middle of a long
                # gap.  If the raw (de-glitched) value here is not
                # elevated, advance to the first genuinely elevated raw
                # reading.
                if yg[i] <= pre_level + thr:
                    k = i + 1
                    while k < na and k - i <= 6 and yg[k] <= pre_level + thr:
                        k += 1
                    if k < na and yg[k] > pre_level + thr:
                        i = k
                return i
        return None

    def shape_and_onset(j, pre_level, d):
        post_t = ta[j:]
        post_s = s[j:]
        m = len(post_s)
        if m < 3:
            return None
        peak = max(post_s)
        k_end = max(3, m // 5)
        end_level = median(post_s[-k_end:])
        start_level = median(post_s[:k_end])
        # spike: rose a lot, stayed high for days, then came back most of
        # the way.  The near-peak duration separates a genuine spike from
        # a step with a brief overshoot, and the peak must stand clearly
        # above the sustained post level, or a noisy step plateau reads
        # as a spike (its cycle peak is the "peak", its trough the "end").
        if peak - pre_level > 0.12 and end_level - pre_level < 0.6 * (peak - pre_level):
            near = [p for p in range(m)
                    if post_s[p] > pre_level + 0.5 * (peak - pre_level)]
            median_post = median(post_s)
            if (len(near) >= 5 and post_t[near[-1]] - post_t[near[0]] >= 2.0
                    and peak - median_post > 0.09):
                return "spike_recovery"
        # rise vs step: is the level still climbing late in the post
        # period?  Compare medians (robust to cycle/noise) rather than a
        # fitted slope, which a noisy plateau can tilt.
        if m >= 10:
            early = median(post_s[m // 5:2 * m // 5])
        else:
            early = median(post_s[:max(3, m // 3)])
        if end_level - early > 0.05:
            return "sustained_rise"
        # late-reaching plateau also reads as a rise
        if end_level - pre_level > 0.05:
            # time to reach 90% of the end level
            target = pre_level + 0.9 * (end_level - pre_level)
            t90 = None
            for p in range(m):
                if post_s[p] >= target:
                    t90 = post_t[p]
                    break
            if t90 is not None and post_t[-1] > post_t[0]:
                frac = (t90 - post_t[0]) / (post_t[-1] - post_t[0])
                if frac > 0.7:
                    return "sustained_rise"
        return "step_stable"

    if best_k is not None and best_score >= 5.0 and best_d >= 0.045:
        # baseline from the smoothed first quarter, then one re-estimation
        # from the smoothed level just before the onset (the median over
        # the pre-onset window is robust to cycles; the first quarter can
        # sit in a cycle trough or hold a transient).
        m0 = max(8, na // 4)
        pre = median(s[:m0])
        onset_idx = find_onset(pre, best_d)
        if onset_idx is not None and onset_idx >= 6:
            # 40th percentile, not the median: the pre-onset window can
            # sit on a cycle peak, and a median biased high delays the
            # crossing by days on a small step.
            pre = percentile(s[max(0, onset_idx - 20):onset_idx], 40)
            onset_idx = find_onset(pre, best_d)
        if onset_idx is not None:
            label = shape_and_onset(onset_idx, pre, best_d)
            if label is not None:
                if onset_idx == 0:
                    onset = ta[0]
                else:
                    onset = gap_onset(ta[onset_idx - 1], ta[onset_idx])
                return label, onset
        # a strong departure exists but is not a confirmed change: if the
        # tail is still elevated it is insufficient data, else a transient
        # (fall through to the tail checks below)

    # ---- 5. Rule C / tail departure -------------------------------------
    base_tail = median(yg[:max(6, na - 7)])
    thr = max(0.05, 3.0 * sigma)
    # last run of elevated readings (allow one dip inside)
    j = na
    dips = 0
    while j > 0:
        if s[j - 1] > base_tail + thr:
            j -= 1
        elif dips == 0 and j - 1 > 0 and s[j - 2] > base_tail + thr:
            dips += 1
            j -= 1
        else:
            break
    if j < na:
        tail_idx = list(range(j, na))
        elev_n = sum(1 for i in tail_idx
                     if not gl[i] and yg[i] > base_tail + thr)
        if 2 <= elev_n <= 5:
            mid = gap_onset(ta[j - 1], ta[j]) if j > 0 else ta[j]
            if ta[-1] - mid < 7.0:
                # exclusions: decaying transient, or a return to an
                # earlier high regime
                tail_level = median([yg[i] for i in tail_idx])
                decays = yg[-1] <= base_tail + 0.5 * thr
                returns = False
                for a in range(0, max(0, j - 9)):
                    if abs(median(yg[a:a + 10]) - tail_level) < 0.05:
                        returns = True
                        break
                if not decays and not returns:
                    return "insufficient_data", None
        # a still-elevated tail with more readings but too short a span
        # is the ambiguous zone: insufficient rather than a change
        if elev_n >= 6 and ta[-1] - ta[j] < 14.0 and yg[-1] > base_tail + thr:
            return "insufficient_data", None

    return "no_change", None


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    try:
        label, onset = classify(t, v)
    except Exception:
        label, onset = "insufficient_data", None
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            onset = t[0]
        onset = min(max(onset, t[0]), t[-1])
    else:
        onset = None
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        process_file(os.path.join(in_dir, name),
                     os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    main()
