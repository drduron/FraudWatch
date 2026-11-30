import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import stream_generator


class RecordingKinesisClient:
    def __init__(self):
        self.records = []

    def put_record(self, **record):
        self.records.append(record)


class StreamGeneratorOrderingTests(unittest.TestCase):
    def test_demo_attack_keeps_event_time_at_trigger_transaction(self):
        trigger = {
            "time": "2020-06-21 12:14:25",
            "home_lat": 40.0,
            "home_long": -73.0,
            "card_id": "card-1",
            "merchant": "original",
            "category": "shopping_net",
            "amount": 20.0,
            "merchant_lat": 40.1,
            "merchant_long": -73.1,
        }

        attack = stream_generator.make_attack(trigger, 6)

        self.assertEqual(len(attack), 6)
        self.assertEqual({row["time"] for row in attack}, {trigger["time"]})

    def test_kinesis_sink_uses_ordered_put_record_calls(self):
        sink = object.__new__(stream_generator.KinesisSink)
        sink.client = RecordingKinesisClient()
        sink.stream = "transactions"
        batch = [
            {"card_id": "card-1", "transaction_id": "first"},
            {"card_id": "card-2", "transaction_id": "second"},
        ]

        sink.send(batch)

        self.assertEqual(
            [record["Data"] for record in sink.client.records],
            [b'{"card_id": "card-1", "transaction_id": "first"}',
             b'{"card_id": "card-2", "transaction_id": "second"}'],
        )


if __name__ == "__main__":
    unittest.main()
