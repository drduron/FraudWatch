"""Incremental, label-free history features for ordered transaction streams."""
from collections import deque

import numpy as np
import pandas as pd

from data import LABEL
from features import CATEGORIES, FEATURE_VERSION, haversine


STATE_FORMAT_VERSION = 1
DAY = 86400
WINDOWS = (3 * DAY, 7 * DAY, 30 * DAY)


def _new_stats():
    return [0, 0.0, 0.0]


def _add_stats(stats, value):
    stats[0] += 1
    stats[1] += value
    stats[2] += value * value


def _stats(store, key):
    return store.setdefault(key, _new_stats())


def _mean(stats, empty=-1.0):
    return stats[1] / stats[0] if stats and stats[0] else empty


def _std(stats):
    if not stats or not stats[0]:
        return 0.0
    return float(np.sqrt(max(stats[2] / stats[0] - (stats[1] / stats[0]) ** 2, 0.0)))


def _window(rows, ts, seconds, value):
    selected = [row for row in rows if ts - row["ts"] <= seconds]
    return len(selected), sum(value(row) for row in selected)


def _rolling_values(rows, ts, seconds, value):
    return [value(row) for row in rows if row["ts"] < ts and ts - row["ts"] <= seconds]


class IncrementalFeatureState:
    """Compact aggregates plus short rolling queues needed to score the next ordered transaction."""

    def __init__(self):
        self.format_version = STATE_FORMAT_VERSION
        self.feature_version = FEATURE_VERSION
        self.cards = {}
        self.merchant_amounts = {}
        self.merchants = {}
        self.categories = {}
        self.merchant_distances = {}
        self.category_distances = {}
        self.merchant_coordinates = {}
        self.merchant_states = {}
        self.segments = {}
        self.first_month = None
        self.current_month = None
        self.last_ts = None
        self.seen_ids = set()
        self.seen_order = deque()
        self.job_cache = {}
        self.card_indices = {}
        self.merchant_indices = {}
        self.base_visits = np.zeros((8, 8), dtype=np.int32)
        self.month_visits = np.zeros((8, 8), dtype=np.int32)
        self.sim_vectors = {}

    def _ensure_indices(self, card, merchant):
        if card not in self.card_indices:
            self.card_indices[card] = len(self.card_indices)
        if merchant not in self.merchant_indices:
            self.merchant_indices[merchant] = len(self.merchant_indices)
        rows, cols = len(self.card_indices), len(self.merchant_indices)
        old_rows, old_cols = self.base_visits.shape
        if rows > old_rows or cols > old_cols:
            new_rows = max(rows, old_rows * 2) if rows > old_rows else old_rows
            new_cols = max(cols, old_cols * 2) if cols > old_cols else old_cols
            for name in ("base_visits", "month_visits"):
                old = getattr(self, name)
                expanded = np.zeros((new_rows, new_cols), dtype=np.int32)
                expanded[:old.shape[0], :old.shape[1]] = old
                setattr(self, name, expanded)
        return self.card_indices[card], self.merchant_indices[merchant]

    def _advance_month(self, month):
        if self.current_month is None:
            self.first_month = self.current_month = month
            return
        if month < self.current_month:
            raise ValueError(
                f"Out-of-order transaction month {month}; state is already at {self.current_month}"
            )
        if month > self.current_month:
            rows, cols = len(self.card_indices), len(self.merchant_indices)
            self.base_visits[:rows, :cols] += self.month_visits[:rows, :cols]
            self.month_visits.fill(0)
            self.current_month = month
            self.sim_vectors.clear()

    def _similarity_vector(self, merchant):
        cached = self.sim_vectors.get(merchant)
        if cached is not None:
            return cached
        index = self.merchant_indices.get(merchant)
        if index is None:
            return None
        visits = self.base_visits[:len(self.card_indices), index].astype(float)
        vector = np.log1p(visits)
        norm = np.linalg.norm(vector)
        normalized = vector / norm if norm else vector
        self.sim_vectors[merchant] = normalized
        return normalized

    def _merchant_similarity(self, left, right):
        if left == right:
            return 0.0
        a = self._similarity_vector(left)
        b = self._similarity_vector(right)
        if a is None or b is None:
            return 0.0
        # Newly observed cards have zero visits in all completed months.
        n = min(len(a), len(b))
        return float(np.float32(np.dot(a[:n], b[:n])))

    def _job_values(self, row, card, age, log_amt, job_model, cache):
        if card in cache:
            model_value, stat_value = cache[card]
        else:
            card_rows = job_model._cards(
                pd.DataFrame([{
                    "cc_num": row["cc_num"],
                    "job": str(row["job"]),
                    "state": str(row["state"]),
                    "age": age,
                }]),
                with_target=False,
            )
            card_id = card_rows["cc_num"].iloc[0]
            if card_id in job_model.oof_.index:
                model_value, stat_value = job_model.oof_.loc[
                    card_id, ["job_bp_model", "job_bp_stat"]
                ].to_numpy(dtype=float)
            else:
                model_estimate, stat_estimate = job_model._predict(card_rows, job_model.parts_)
                model_value, stat_value = float(model_estimate[0]), float(stat_estimate[0])
            cache[card] = (float(model_value), float(stat_value))
        return model_value, stat_value, log_amt - model_value

    @staticmethod
    def _card_state():
        return {
            "first_ts": None,
            "last_ts": None,
            "last_merchant_ts": {},
            "count": 0,
            "sum_amt": 0.0,
            "sum_night": 0.0,
            "hours": [0] * 24,
            "hour_blocks": [0] * 8,
            "by_category": {},
            "by_merchant": {},
            "max_amt": None,
            "recent": deque(),
        }

    def process_row(self, row, job_model, job_cache=None, track_seen=True):
        if job_cache is None:
            job_cache = self.job_cache
        transaction_id = str(row["trans_num"])
        if track_seen and transaction_id in self.seen_ids:
            return None

        ts = int(row["ts"])
        if self.last_ts is not None and ts < self.last_ts:
            raise ValueError(
                f"Out-of-order transaction timestamp {ts}; state is already at {self.last_ts}. "
                "Use one ordered Kinesis shard and replay events chronologically."
            )

        card = int(row["cc_num"])
        merchant = str(row["merchant"])
        category = str(row["category"])
        state = str(row["state"])
        dt = pd.Timestamp(row["dt"])
        dob = pd.Timestamp(row["dob"])
        month_key = dt.year * 12 + dt.month
        self._advance_month(month_key)
        card_index, merchant_index = self._ensure_indices(card, merchant)

        amt = float(row["amt"])
        hour = dt.hour
        dow = dt.day_of_week
        month = dt.month
        age = (dt - dob).days / 365.25
        log_amt = float(np.log1p(amt))
        dist = float(haversine(
            float(row["lat"]), float(row["long"]),
            float(row["merch_lat"]), float(row["merch_long"]),
        ))
        night = float(hour in (22, 23, 0, 1, 2, 3))
        hour_block = hour // 3
        day_key = ts // DAY

        card_state = self.cards.setdefault(card, self._card_state())
        recent = list(card_state["recent"])
        recent_30d = [event for event in recent if ts - event["ts"] <= WINDOWS[2]]

        user_windows = {}
        for days in (3, 7, 30):
            seconds = days * DAY
            amounts = [event["amt"] for event in recent_30d if ts - event["ts"] <= seconds]
            user_windows[days] = (len(amounts), sum(amounts))
        user_count = card_state["count"]
        user_mean_all = card_state["sum_amt"] / user_count if user_count else -1.0

        um_counts = {}
        for days in (3, 7, 30):
            seconds = days * DAY
            um_counts[days] = sum(
                event["merchant"] == merchant and ts - event["ts"] <= seconds
                for event in recent_30d
            )

        merchant_all = self.merchants.get(merchant)
        merchant_all = merchant_all if merchant_all is not None else _new_stats()
        merchant_recent = self.merchant_amounts.setdefault(merchant, deque())
        while merchant_recent and ts - merchant_recent[0][0] > WINDOWS[2]:
            merchant_recent.popleft()
        merchant_30d = [value for event_ts, value in merchant_recent if ts - event_ts <= WINDOWS[2]]
        merchant_mean_all = _mean(merchant_all)
        merchant_std_all = _std(merchant_all)
        merchant_30d_mean = float(np.mean(merchant_30d)) if merchant_30d else -1.0
        category_all = self.categories.get(category)
        category_mean = _mean(category_all) if category_all else -1.0
        amt_vs_category = amt / max(category_mean, 1e-6) if category_mean > 0 else -1.0

        job_model_value, job_stat_value, amt_vs_job = self._job_values(
            row, card, age, log_amt, job_model, job_cache
        )

        similarity_values = {7: [], 30: []}
        if month_key != self.first_month:
            for event in recent_30d:
                age_s = ts - event["ts"]
                if age_s <= WINDOWS[1]:
                    similarity_values[7].append(
                        self._merchant_similarity(merchant, event["merchant"])
                    )
                similarity_values[30].append(
                    self._merchant_similarity(merchant, event["merchant"])
                )

        merchant_dist = self.merchant_distances.get(merchant)
        category_dist = self.category_distances.get(category)
        merchant_dist_mean = _mean(merchant_dist, 0.0) if merchant_dist else 0.0
        category_dist_mean = _mean(category_dist, 0.0) if category_dist else 0.0
        merchant_dist_std = _std(merchant_dist)
        category_dist_std = _std(category_dist)
        mdist_z = (
            (dist - merchant_dist_mean) / (merchant_dist_std + 1)
            if merchant_dist and merchant_dist[0] > 5 else 0.0
        )
        cdist_z = (
            (dist - category_dist_mean) / (category_dist_std + 1)
            if category_dist and category_dist[0] > 5 else 0.0
        )
        coords = self.merchant_coordinates.get(merchant)
        mloc_dev = 0.0
        if coords and coords[0]:
            mloc_dev = float(haversine(
                float(row["merch_lat"]), float(row["merch_long"]),
                coords[1] / coords[0], coords[2] / coords[0],
            ))
        pair_count = self.merchant_states.get((merchant, state), 0)

        last_ts = card_state["last_ts"]
        since_last = ts - last_ts if last_ts is not None else -1
        last_merchant_ts = card_state["last_merchant_ts"].get(merchant)
        since_last_merchant = ts - last_merchant_ts if last_merchant_ts is not None else -1

        velocity = {}
        for seconds, name in ((3600, "1h"), (6 * 3600, "6h"), (DAY, "24h")):
            count, total = _window(recent, ts, seconds, lambda event: event["amt"])
            velocity[name] = (count, total / count if count else -1.0, total)
        u_cnt_1h, u_mean_1h, _ = velocity["1h"]
        u_cnt_6h, u_mean_6h, _ = velocity["6h"]
        u_cnt_24h, u_mean_24h, u_sum_24h = velocity["24h"]
        amt_vs_u24h = amt / max(u_mean_24h, 1e-6) if u_mean_24h > 0 else -1.0
        max_amt_24h = _rolling_values(recent, ts, DAY, lambda event: event["amt"])
        max_amt_72h = _rolling_values(recent, ts, 3 * DAY, lambda event: event["amt"])

        night_24h = [event for event in recent if ts - event["ts"] <= DAY]
        night_72h = [event for event in recent if ts - event["ts"] <= 3 * DAY]
        u_night_frac_all = card_state["sum_night"] / user_count if user_count else -1.0

        category_card = card_state["by_category"].get(category, _new_stats())
        category_30d_amounts = [
            event["amt"] for event in recent_30d
            if event["category"] == category
        ]
        uc_frac_all = category_card[0] / user_count if user_count else -1.0
        uc_mean_all = _mean(category_card)
        amt_vs_uc = amt / max(uc_mean_all, 1e-6) if uc_mean_all > 0 else -1.0

        previous = list(card_state["recent"])
        lag = {}
        for k in range(1, 6):
            lag[k] = previous[-k] if len(previous) >= k else None
        lag_fields = {}
        for k in (1, 2, 3, 4, 5):
            event = lag[k]
            lag_fields[f"lag{k}_amt_vs_cat"] = event["amt_vs_cat"] if event else -1.0
            lag_fields[f"lag{k}_hour"] = event["hour"] if event else -1.0
            if k <= 3:
                lag_fields[f"lag{k}_amt"] = event["amt"] if event else -1.0
            if k > 1:
                lag_fields[f"hours_since_lag{k}"] = (
                    (ts - event["ts"]) / 3600 if event else -1.0
                )
        lag_fields["lag1_same_category"] = (
            -1.0 if lag[1] is None
            else float(lag[1]["category"] == category)
        )
        for k in (1, 2, 3):
            event = lag[k]
            lag_fields[f"lag{k}_category_code"] = (
                float(CATEGORIES.index(event["category"]))
                if event and event["category"] in CATEGORIES else -1.0
            )
        lag_fields["lag1_amt_z_m"] = lag[1]["amt_z_m"] if lag[1] else 0.0

        avc_pos = max(amt_vs_category, 0.0)
        odd = float(night and amt_vs_category > 2)
        burst_24h = [event for event in recent if ts - event["ts"] <= DAY]
        burst_72h = [event for event in recent if ts - event["ts"] <= 3 * DAY]
        odd_24h = sum(event["odd"] for event in burst_24h)
        odd_72h = sum(event["odd"] for event in burst_72h)
        avc_24h = [event["avc_pos"] for event in burst_24h]
        avc_72h = [event["avc_pos"] for event in burst_72h]
        rolling_avc_24h = _rolling_values(recent, ts, DAY, lambda event: event["avc_pos"])
        rolling_avc_72h = _rolling_values(recent, ts, 3 * DAY, lambda event: event["avc_pos"])

        hour_count = card_state["hours"][hour]
        block_count = card_state["hour_blocks"][hour_block]
        hour_fraction = hour_count / user_count if user_count else -1.0
        block_fraction = block_count / user_count if user_count else -1.0
        today_count = sum(event["ts"] // DAY == day_key for event in recent)
        amt_count_30 = user_windows[30][0]
        today_vs_typical = (
            today_count / max(amt_count_30 / 30, 1e-6)
            if amt_count_30 else -1.0
        )
        user_max = card_state["max_amt"]
        category_max = category_card[3] if len(category_card) > 3 else None
        amt_vs_user_max = amt / max(user_max, 1e-6) if user_max and user_max > 0 else -1.0
        amt_vs_category_max = (
            amt / max(category_max, 1e-6) if category_max and category_max > 0 else -1.0
        )

        age_band = "y" if age < 25 else "a" if age < 50 else "o"
        segment = f"{row['gender']}_{age_band}_{'u' if float(row['city_pop']) >= 2500 else 'r'}"
        segment_stats = self.segments.get((segment, category))
        segment_mean = _mean(segment_stats)
        segment_std = _std(segment_stats)
        amt_vs_segment = amt / max(segment_mean, 1e-6) if segment_mean > 0 else -1.0
        amt_z_segment = (
            (amt - segment_mean) / (segment_std + 1)
            if segment_stats and segment_stats[0] > 5 else 0.0
        )

        recent_features = {}
        for n in (5, 10):
            last_n = previous[-n:]
            recent_features[f"last{n}_night_frac"] = (
                float(np.mean([event["night"] for event in last_n])) if last_n else -1.0
            )
            recent_features[f"last{n}_avc_mean"] = (
                float(np.mean([event["avc_pos"] for event in last_n])) if last_n else -1.0
            )
            recent_features[f"last{n}_avc_max"] = (
                float(max(event["avc_pos"] for event in last_n)) if last_n else -1.0
            )

        features = {
            "amt": amt, "city_pop": float(row["city_pop"]), "hour": hour, "dow": dow,
            "month": month, "age": age, "dist_um_km": dist,
            "u_amt_cnt_3": user_windows[3][0], "u_amt_mean_3": user_windows[3][1] / user_windows[3][0] if user_windows[3][0] else -1.0,
            "u_amt_cnt_7": user_windows[7][0], "u_amt_mean_7": user_windows[7][1] / user_windows[7][0] if user_windows[7][0] else -1.0,
            "u_amt_cnt_30": user_windows[30][0], "u_amt_mean_30": user_windows[30][1] / user_windows[30][0] if user_windows[30][0] else -1.0,
            "u_amt_cnt_all": user_count, "u_amt_mean_all": user_mean_all,
            "acct_age_days": (ts - card_state["first_ts"]) / DAY if user_count else -1.0,
            "amt_vs_u30": amt / max(user_windows[30][1] / user_windows[30][0], 1e-6) if user_windows[30][0] and user_windows[30][1] > 0 else -1.0,
            "amt_vs_uall": amt / max(user_mean_all, 1e-6) if user_mean_all > 0 else -1.0,
            "um_cnt_3": um_counts[3], "um_cnt_7": um_counts[7], "um_cnt_30": um_counts[30],
            "um_cnt_all": card_state["by_merchant"].get(merchant, 0),
            "m_amt_cnt_30": len(merchant_30d), "m_amt_mean_30": merchant_30d_mean,
            "m_amt_cnt_all": merchant_all[0], "m_amt_mean_all": merchant_mean_all,
            "m_amt_std_all": merchant_std_all,
            "amt_vs_m_all": amt / max(merchant_mean_all, 1e-6) if merchant_mean_all > 0 else -1.0,
            "amt_z_m": (amt - merchant_mean_all) / (merchant_std_all + 1) if merchant_all[0] > 5 else 0.0,
            "cat_amt_mean_all": category_mean,
            "amt_vs_cat": amt_vs_category,
            "job_bp_model": job_model_value, "job_bp_stat": job_stat_value,
            "amt_vs_job_bp": amt_vs_job,
            "sim_mean_7": float(np.mean(similarity_values[7])) if similarity_values[7] else (-1.0 if month_key != self.first_month else np.nan),
            "sim_max_7": float(max(similarity_values[7])) if similarity_values[7] else (-1.0 if month_key != self.first_month else np.nan),
            "sim_mean_30": float(np.mean(similarity_values[30])) if similarity_values[30] else (-1.0 if month_key != self.first_month else np.nan),
            "sim_max_30": float(max(similarity_values[30])) if similarity_values[30] else (-1.0 if month_key != self.first_month else np.nan),
            "mdist_z": mdist_z, "cdist_z": cdist_z,
            "mloc_dev_km": mloc_dev, "ms_pair_n": float(np.log1p(pair_count)),
            "since_last_s": since_last,
            "log_since_last": float(np.log1p(since_last)) if since_last >= 0 else -1.0,
            "since_last_merch_s": since_last_merchant,
            "u_cnt_1h": u_cnt_1h, "u_amt_mean_1h": u_mean_1h,
            "u_cnt_6h": u_cnt_6h, "u_amt_mean_6h": u_mean_6h,
            "u_cnt_24h": u_cnt_24h, "u_amt_mean_24h": u_mean_24h,
            "u_amt_sum_24h": u_sum_24h, "amt_vs_u24h": amt_vs_u24h,
            "u_amt_max_24h": max(max_amt_24h) if max_amt_24h else -1.0,
            "u_amt_max_72h": max(max_amt_72h) if max_amt_72h else -1.0,
            "is_night": night, "u_night_cnt_24h": sum(event["night"] for event in night_24h),
            "u_night_cnt_72h": sum(event["night"] for event in night_72h),
            "u_night_frac_all": u_night_frac_all,
            "uc_cnt_all": category_card[0], "uc_cnt_30": len(category_30d_amounts),
            "uc_frac_all": uc_frac_all, "amt_vs_uc": amt_vs_uc,
            "u_odd_cnt_24h": odd_24h, "u_odd_cnt_72h": odd_72h,
            "u_avc_mean_24h": float(np.mean(avc_24h)) if avc_24h else -1.0,
            "u_avc_mean_72h": float(np.mean(avc_72h)) if avc_72h else -1.0,
            "u_avc_max_24h": max(rolling_avc_24h) if rolling_avc_24h else -1.0,
            "u_avc_max_72h": max(rolling_avc_72h) if rolling_avc_72h else -1.0,
            "uh_frac_all": hour_fraction, "uhb_frac_all": block_fraction,
            "u_cnt_today": today_count, "today_vs_typical": today_vs_typical,
            "amt_vs_umax": amt_vs_user_max, "amt_vs_ucmax": amt_vs_category_max,
            "amt_vs_segcat": amt_vs_segment, "amt_z_segcat": amt_z_segment,
            **lag_fields, **recent_features,
            "trans_num": row["trans_num"], "cc_num": row["cc_num"], "ts": ts,
            "trans_date_trans_time": row["trans_date_trans_time"],
            "source": row.get("source", "input"), LABEL: row.get(LABEL, np.nan),
            "merchant": merchant, "category": category, "gender": str(row["gender"]),
            "state": state, "log_amt": log_amt,
            "lat": float(row["lat"]), "long": float(row["long"]),
            "merch_lat": float(row["merch_lat"]), "merch_long": float(row["merch_long"]),
        }

        event = {
            "ts": ts, "amt": amt, "merchant": merchant, "category": category,
            "hour": hour, "night": night, "avc_pos": avc_pos, "odd": odd,
            "amt_vs_cat": amt_vs_category, "amt_z_m": features["amt_z_m"],
        }
        self._update(row, card, merchant, category, state, segment, dist, event,
                     card_index, merchant_index, day_key)
        self.last_ts = ts
        if track_seen:
            self.seen_ids.add(transaction_id)
            self.seen_order.append(transaction_id)
            if len(self.seen_order) > 10000:
                self.seen_ids.discard(self.seen_order.popleft())
        return features

    def _update(self, row, card, merchant, category, state, segment, dist, event,
                card_index, merchant_index, day_key):
        ts = event["ts"]
        amt = event["amt"]
        card_state = self.cards[card]
        if card_state["first_ts"] is None:
            card_state["first_ts"] = ts
        card_state["last_ts"] = ts
        card_state["last_merchant_ts"][merchant] = ts
        card_state["count"] += 1
        card_state["sum_amt"] += amt
        card_state["sum_night"] += event["night"]
        card_state["hours"][event["hour"]] += 1
        card_state["hour_blocks"][event["hour"] // 3] += 1
        card_category = card_state["by_category"].setdefault(category, [0, 0.0, 0.0, None])
        _add_stats(card_category, amt)
        card_category[3] = amt if card_category[3] is None else max(card_category[3], amt)
        card_state["by_merchant"][merchant] = card_state["by_merchant"].get(merchant, 0) + 1
        card_state["max_amt"] = amt if card_state["max_amt"] is None else max(card_state["max_amt"], amt)
        recent = card_state["recent"]
        while len(recent) > 10 and ts - recent[0]["ts"] > WINDOWS[2]:
            recent.popleft()
        recent.append(event)

        merchant_stats = _stats(self.merchants, merchant)
        _add_stats(merchant_stats, amt)
        category_stats = _stats(self.categories, category)
        _add_stats(category_stats, amt)
        amounts = self.merchant_amounts.setdefault(merchant, deque())
        while amounts and ts - amounts[0][0] > WINDOWS[2]:
            amounts.popleft()
        amounts.append((ts, amt))

        _add_stats(_stats(self.merchant_distances, merchant), dist)
        _add_stats(_stats(self.category_distances, category), dist)
        coords = self.merchant_coordinates.setdefault(merchant, [0, 0.0, 0.0])
        coords[0] += 1
        coords[1] += float(row["merch_lat"])
        coords[2] += float(row["merch_long"])
        pair = (merchant, state)
        self.merchant_states[pair] = self.merchant_states.get(pair, 0) + 1
        _add_stats(_stats(self.segments, (segment, category)), amt)

        self.month_visits[card_index, merchant_index] += 1

    def process_frame(self, frame, job_model, track_seen=True, emit=True, progress=None):
        outputs = []
        columns = list(frame.columns)
        for index, values in enumerate(frame.itertuples(index=False, name=None), 1):
            row = dict(zip(columns, values))
            result = self.process_row(row, job_model, track_seen=track_seen)
            if result is not None and emit:
                outputs.append(result)
            if progress and index % 100000 == 0:
                progress(index)
        return pd.DataFrame(outputs) if emit else None

    def validate(self):
        if self.format_version != STATE_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported incremental state format {self.format_version}; expected {STATE_FORMAT_VERSION}"
            )
        if self.feature_version != FEATURE_VERSION:
            raise ValueError(
                f"State feature version {self.feature_version} does not match code {FEATURE_VERSION}"
            )
