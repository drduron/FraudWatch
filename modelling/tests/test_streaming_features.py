import pickle
import unittest

import numpy as np
import pandas as pd

from data import prepare
from features import HISTORY_FEATURES, add_history_features
from streaming_features import IncrementalFeatureState


class DummyJobBuyingPower:
    def __init__(self, cards):
        self.oof_ = pd.DataFrame(
            {"job_bp_model": [1.0 + index for index in range(len(cards))],
             "job_bp_stat": [0.5 + index for index in range(len(cards))]},
            index=cards,
        )
        self.parts_ = None

    @staticmethod
    def _cards(rows, with_target):
        return rows[["cc_num", "job", "state", "age"]].drop_duplicates("cc_num")

    @staticmethod
    def _predict(cards, parts):
        return np.zeros(len(cards)), np.zeros(len(cards))

    def transform(self, frame):
        frame["job_bp_model"] = frame["cc_num"].map(self.oof_["job_bp_model"])
        frame["job_bp_stat"] = frame["cc_num"].map(self.oof_["job_bp_stat"])
        frame["amt_vs_job_bp"] = frame["log_amt"] - frame["job_bp_model"]
        return frame


def transactions(count=64):
    rows = []
    start = pd.Timestamp("2019-01-01")
    for index in range(count):
        card_index = index % 4
        merchant_index = (index // 3 + card_index) % 5
        category = (
            "shopping_net", "gas_transport", "food_dining", "grocery_pos", "travel"
        )[(index // 2 + card_index) % 5]
        if index < 16:
            dt = start + pd.Timedelta(hours=index * 3)
            if index == 1 or index == 2:
                dt = start
            elif index == 3:
                dt = start + pd.Timedelta(hours=1)
            elif index == 5:
                dt = start + pd.Timedelta(hours=6)
        else:
            dt = start + pd.Timedelta(days=35 + (index - 16) * 2, hours=index % 7)
        rows.append({
            "trans_date_trans_time": dt.strftime("%Y-%m-%d %H:%M:%S"),
            "trans_num": f"txn-{index:04}",
            "dob": "1980-03-15",
            "cc_num": 1000000000000000 + card_index,
            "amt": float(12 + (index * 17) % 230),
            "zip": 10000 + card_index,
            "lat": 40.0 + card_index * 0.1,
            "long": -73.0 - card_index * 0.1,
            "city_pop": 1000 + card_index * 2000,
            "unix_time": int(dt.timestamp()),
            "merch_lat": 40.2 + merchant_index * 0.2,
            "merch_long": -73.2 - merchant_index * 0.2,
            "merchant": f"merchant-{merchant_index}",
            "category": category,
            "gender": "F" if card_index % 2 else "M",
            "state": "NY",
            "job": f"job-{card_index}",
            "city": f"city-{card_index}",
            "is_fraud": 0,
            "source": "input",
        })
    return pd.DataFrame(rows)


class StreamingFeatureParityTests(unittest.TestCase):
    def test_incremental_features_match_batch_history_features(self):
        raw = transactions()
        prepared = prepare(raw)
        ordered = prepared.sort_values(
            ["ts", "cc_num", "trans_num"], kind="stable"
        ).reset_index(drop=True)
        cards = sorted(prepared["cc_num"].unique())
        job_model = DummyJobBuyingPower(cards)

        expected = add_history_features(prepared.copy())
        job_model.transform(expected)
        state = IncrementalFeatureState()
        state.process_frame(ordered.iloc[:31], job_model)
        state = pickle.loads(pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL))
        actual = state.process_frame(ordered.iloc[31:], job_model)

        expected = expected.set_index("trans_num").loc[actual["trans_num"]]
        for column in HISTORY_FEATURES:
            np.testing.assert_allclose(
                actual[column].to_numpy(dtype=float),
                expected[column].to_numpy(dtype=float),
                rtol=1e-8,
                atol=1e-8,
                equal_nan=True,
                err_msg=column,
            )

    def test_state_rejects_out_of_order_transactions(self):
        raw = prepare(transactions(4))
        ordered = raw.sort_values(
            ["ts", "cc_num", "trans_num"], kind="stable"
        ).reset_index(drop=True)
        job_model = DummyJobBuyingPower(sorted(raw["cc_num"].unique()))
        state = IncrementalFeatureState()
        state.process_frame(ordered.iloc[:2], job_model)
        older_unseen = ordered.iloc[:1].copy()
        older_unseen["trans_num"] = "unseen-older-transaction"

        with self.assertRaisesRegex(ValueError, "Out-of-order"):
            state.process_frame(older_unseen, job_model)

    def test_recent_replays_are_skipped(self):
        prepared = prepare(transactions(1))
        job_model = DummyJobBuyingPower(sorted(prepared["cc_num"].unique()))
        state = IncrementalFeatureState()
        state.process_frame(prepared, job_model)

        duplicate = state.process_frame(prepared, job_model)

        self.assertTrue(duplicate.empty)
        self.assertEqual(state.cards[int(prepared["cc_num"].iloc[0])]["count"], 1)


if __name__ == "__main__":
    unittest.main()
