"""FraudWatch live dashboard: read the pipeline's three Kinesis streams and push merged rows to the browser.

Streams (any order, any number of shards):
  transactions  raw transactions from stream_generator.py                      (no event_type)
  predictions   scoring Lambda output, {"event_type":"prediction", ...}       (OUTPUT_STREAM_NAME)
  reports       agent Lambda output, {"event_type":"agent_report", ...}       (REPORT_STREAM_NAME)

Records are merged by transaction_id exactly like lambda_function_consolidator.py, so the page shows one row per
transaction that fills in as the model and then the agent answer. Delivery is at-least-once; duplicates just
overwrite the same row.

Usage:
  python dashboard/server.py --transactions-stream fraudwatch-transactions \
      --predictions-stream fraudwatch-predictions --reports-stream fraudwatch-reports --region us-east-1
  python dashboard/server.py --demo          # synthetic events in the same format, no AWS needed

Then open http://localhost:8080.
"""
import argparse
import json
import os
import queue
import random
import sys
import threading
import time
import uuid
from collections import OrderedDict
from datetime import datetime, timedelta
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DASHBOARD_DIR = Path(__file__).resolve().parent
STATIC_DIR = DASHBOARD_DIR / "static"
MODEL_INFO = DASHBOARD_DIR.parent / "modelling" / "artifacts" / "lightgbm" / "model_info.json"

STREAM_ROLES = ("transactions", "predictions", "reports")


# ---- Parsing (mirrors lambda_function_consolidator.event_update) --------------------------------------------
def mask_card(value):
    digits = str(value or "")
    return f"...{digits[-4:]}" if digits else None


def classify(payload):
    """Return (transaction_id, kind, attributes) for one stream record. Raises ValueError on bad input."""
    if not isinstance(payload, dict):
        raise ValueError("payload must be a JSON object")
    event_type = payload.get("event_type")

    if event_type == "prediction":
        prediction = payload.get("prediction")
        if not isinstance(prediction, dict) or not prediction.get("transaction_id"):
            raise ValueError("prediction event is missing its transaction_id")
        transaction_id = str(prediction["transaction_id"])
        prediction = dict(prediction)
        prediction["card"] = mask_card(prediction.pop("card_id", None))
        attributes = {"prediction": prediction}
        case = payload.get("case")
        if case is not None:
            if not isinstance(case, dict) or str(case.get("trans_num")) != transaction_id:
                raise ValueError("prediction case does not match its transaction")
            case = dict(case)
            case.pop("cc_num", None)
            attributes["case"] = case
        return transaction_id, "prediction", attributes

    if event_type == "agent_report":
        transaction_id = payload.get("transaction_id")
        report = payload.get("agent_output")
        if not transaction_id or not isinstance(report, dict):
            raise ValueError("agent report must include transaction_id and agent_output")
        report = dict(report)
        report.pop("cc_num", None)
        return str(transaction_id), "agent_report", {"agent_output": report}

    if event_type is not None:
        raise ValueError(f"unsupported event_type {event_type!r}")

    transaction_id = payload.get("transaction_id") or payload.get("trans_num")
    if not transaction_id:
        raise ValueError("transaction is missing its transaction_id")
    txn = dict(payload)
    card = txn.pop("card_id", None) or txn.pop("cc_num", None)
    txn["card"] = mask_card(card)
    for private in ("birth_date", "dob", "home_lat", "home_long", "lat", "long"):
        txn.pop(private, None)
    return str(transaction_id), "transaction", {"transaction": txn}


# ---- In-memory merged view + browser fan-out -----------------------------------------------------------------
class Board:
    def __init__(self, max_items):
        self.max_items = max_items
        self.items = OrderedDict()
        self.lock = threading.Lock()
        self.clients = set()
        self.status = {role: {"stream": None, "records": 0, "errors": 0, "last_record_at": None,
                              "behind_ms": None, "state": "off", "message": None} for role in STREAM_ROLES}

    def ingest(self, role, data, arrived=None):
        """Parse one raw record (bytes) from `role` and merge it into its transaction's row.

        `arrived` is the record's Kinesis ApproximateArrivalTimestamp (epoch seconds), so pipeline latencies stay
        right when the dashboard replays older records."""
        st = self.status[role]
        try:
            payload = json.loads(data.decode("utf-8") if isinstance(data, (bytes, bytearray)) else data)
            transaction_id, kind, attributes = classify(payload)
        except (ValueError, UnicodeDecodeError) as exc:
            with self.lock:
                st["errors"] += 1
                st["message"] = f"skipped bad record: {exc}"
            return None
        now = time.time()
        arrived = arrived or now
        with self.lock:
            st["records"] += 1
            st["last_record_at"] = now
            row = self.items.get(transaction_id)
            if row is None:
                row = {"transaction_id": transaction_id, "first_seen": arrived}
                self.items[transaction_id] = row
                while len(self.items) > self.max_items:
                    self.items.popitem(last=False)
            row.update(attributes)
            row["first_seen"] = min(row["first_seen"], arrived)
            row[f"{kind}_at"] = arrived
            row["updated_at"] = now
            snapshot = json.loads(json.dumps(row, default=_json_default))
        self.broadcast("row", snapshot)
        return snapshot

    def rows(self):
        with self.lock:
            return json.loads(json.dumps(list(self.items.values()), default=_json_default))

    def status_snapshot(self):
        with self.lock:
            return json.loads(json.dumps(self.status))

    def subscribe(self):
        q = queue.Queue(maxsize=5000)
        with self.lock:
            self.clients.add(q)
        return q

    def unsubscribe(self, q):
        with self.lock:
            self.clients.discard(q)

    def broadcast(self, event, data):
        message = f"event: {event}\ndata: {json.dumps(data, default=_json_default)}\n\n".encode()
        with self.lock:
            clients = list(self.clients)
        for q in clients:
            try:
                q.put_nowait(message)
            except queue.Full:       # a stalled browser tab; it will resync on reconnect
                self.unsubscribe(q)


def _json_default(value):
    if isinstance(value, Decimal):
        return float(value)
    return str(value)


# ---- Kinesis readers ---------------------------------------------------------------------------------------------
class StreamReader:
    """Poll every shard of one stream with GetRecords and follow resharding. One thread per shard."""

    def __init__(self, board, role, stream, client, start, poll_seconds=1.0):
        self.board, self.role, self.stream, self.client = board, role, stream, client
        self.start_position, self.poll_seconds = start, poll_seconds
        self.started_shards = set()
        self.lock = threading.Lock()
        board.status[role]["stream"] = stream

    def run(self):
        st = self.board.status[self.role]
        try:
            shards, token = [], None
            while True:
                kwargs = {"NextToken": token} if token else {"StreamName": self.stream}
                response = self.client.list_shards(**kwargs)
                shards += response["Shards"]
                token = response.get("NextToken")
                if not token:
                    break
        except Exception as exc:  # noqa: BLE001 - shown on the page
            st.update(state="error", message=f"cannot list shards: {exc}")
            print(f"[{self.role}] {exc}", file=sys.stderr)
            return
        st.update(state="live", message=None)
        ids = {s["ShardId"] for s in shards}
        for shard in shards:
            closed = "EndingSequenceNumber" in shard.get("SequenceNumberRange", {})
            if self.start_position == "LATEST" and closed:
                continue
            # With TRIM_HORIZON start only at the roots; children are picked up when their parent closes.
            if self.start_position == "TRIM_HORIZON" and (
                    shard.get("ParentShardId") in ids or shard.get("AdjacentParentShardId") in ids):
                continue
            self.start_shard(shard["ShardId"], self.start_position)

    def start_shard(self, shard_id, iterator_type, sequence=None):
        with self.lock:
            if shard_id in self.started_shards:
                return
            self.started_shards.add(shard_id)
        threading.Thread(target=self.read_shard, args=(shard_id, iterator_type, sequence), daemon=True).start()

    def iterator(self, shard_id, iterator_type, sequence=None):
        kwargs = {"StreamName": self.stream, "ShardId": shard_id, "ShardIteratorType": iterator_type}
        if sequence:
            kwargs["StartingSequenceNumber"] = sequence
        return self.client.get_shard_iterator(**kwargs)["ShardIterator"]

    def read_shard(self, shard_id, iterator_type, sequence):
        st = self.board.status[self.role]
        last_seq = sequence
        it = self.iterator(shard_id, iterator_type, sequence)
        backoff = self.poll_seconds
        while it:
            try:
                response = self.client.get_records(ShardIterator=it, Limit=1000)
            except Exception as exc:  # noqa: BLE001
                name = type(exc).__name__
                code = getattr(exc, "response", {}).get("Error", {}).get("Code", name)
                if code == "ExpiredIteratorException":
                    it = self.iterator(shard_id, "AFTER_SEQUENCE_NUMBER" if last_seq else self.start_position,
                                       last_seq)
                    continue
                st["message"] = f"{shard_id}: {code}"
                st["errors"] += 1
                time.sleep(min(backoff, 10))
                backoff *= 2
                continue
            backoff = self.poll_seconds
            for record in response.get("Records", []):
                stamp = record.get("ApproximateArrivalTimestamp")
                self.board.ingest(self.role, record["Data"], stamp.timestamp() if stamp else None)
                last_seq = record["SequenceNumber"]
            st["behind_ms"] = response.get("MillisBehindLatest")
            st["state"] = "live"
            it = response.get("NextShardIterator")
            if it is None:   # shard closed by resharding: continue on its children
                for child in response.get("ChildShards", []):
                    self.start_shard(child["ShardId"], "TRIM_HORIZON")
                break
            if not response.get("Records"):
                time.sleep(self.poll_seconds)   # stays well under 5 GetRecords/s per shard


# ---- Demo mode: synthetic records in the pipeline's exact wire formats ---------------------------------------
REASONS = [
    ("AMOUNT_HIGH_FOR_CATEGORY", "Amount is high for this kind of purchase"),
    ("AMOUNT_HIGH_FOR_CARD", "Amount is far above this card's normal spending"),
    ("NIGHT_TIME", "Made late at night"),
    ("RAPID_ACTIVITY", "Unusually many transactions in a short time"),
    ("RECENT_SUSPICIOUS_ACTIVITY", "Card behaved suspiciously just before this"),
    ("UNFAMILIAR_PURCHASE", "Unfamiliar kind of purchase for this card"),
    ("HIGH_RISK_CATEGORY", "Category often targeted by fraud"),
]
CATEGORIES = {"grocery_pos": "Grocery (in store)", "gas_transport": "Gas & transport",
              "shopping_net": "Shopping (online)", "shopping_pos": "Shopping (in store)",
              "misc_net": "Misc (online)", "food_dining": "Food & dining", "entertainment": "Entertainment",
              "home": "Home", "health_fitness": "Health & fitness", "kids_pets": "Kids & pets"}
MERCHANTS = ["Kirlin and Sons", "Sporer-Keebler", "Haley Group", "Johnston-Casper", "Kutch LLC",
             "Rau and Sons", "Lind-Buckridge", "Heathcote LLC", "Stroman, Hudson and Erdman", "Bahringer Group"]


def demo_feed(board, rate, threshold):
    """Emit transactions, then predictions ~0.4 s later, then agent reports a few seconds after flagged ones."""
    clock = datetime(2020, 6, 21, 12, 0, 0)
    cards = [str(random.randint(10 ** 15, 10 ** 16 - 1)) for _ in range(300)]
    pending = []   # (due, role, payload)
    burst = []
    while True:
        now = time.time()
        clock += timedelta(seconds=random.randint(5, 90))
        if not burst and random.random() < 0.004:
            card = random.choice(cards)
            burst = [card] * random.randint(3, 6)
        attack = bool(burst)
        card = burst.pop() if attack else random.choice(cards)
        category = random.choice(["shopping_net", "misc_net"]) if attack else random.choice(list(CATEGORIES))
        amount = round(random.uniform(300, 1200), 2) if attack else round(random.lognormvariate(3.6, 1.0), 2)
        txn = {"transaction_id": ("attack-" if attack else "") + uuid.uuid4().hex[:20], "time": clock.strftime(
            "%Y-%m-%d %H:%M:%S"), "card_id": card, "merchant": random.choice(MERCHANTS), "category": category,
            "amount": amount, "state": random.choice(["NY", "CA", "TX", "PA", "OH"]), "city": "Demo City",
            "zip": 10001, "gender": random.choice("FM"), "job": "Engineer", "unix_time": int(clock.timestamp()),
            "city_population": 25000, "birth_date": "1980-01-01", "home_lat": 40.7, "home_long": -74.0,
            "merchant_lat": 40.8, "merchant_long": -73.9, "sent_time_ms": int(now * 1000)}
        board.ingest("transactions", json.dumps(txn).encode())

        prob = random.betavariate(8, 1.5) if attack else min(random.betavariate(0.25, 30) * (
            4 if random.random() < 0.01 else 1), 0.999)
        flag = int(prob >= threshold)
        prediction = {"transaction_id": txn["transaction_id"], "card_id": card, "time": txn["time"],
                      "merchant": txn["merchant"], "category": category, "amount": amount,
                      "fraud_probability": prob, "fraud_flag": flag}
        event = {"event_type": "prediction", "prediction": prediction}
        if flag:
            found = sorted(random.sample(REASONS, random.randint(1, 3)), key=lambda r: r[0])
            reasons = [{"code": c, "title": t, "text": t.lower(), "weight": round(random.uniform(0.5, 4), 3)}
                       for c, t in found]
            reasons.sort(key=lambda r: -r["weight"])
            event["case"] = {
                "trans_num": txn["transaction_id"], "cc_num": int(card), "card": mask_card(card),
                "time": txn["time"], "merchant": txn["merchant"], "category": category,
                "category_label": CATEGORIES[category], "amount": amount, "fraud_probability": round(prob, 4),
                "threshold": round(threshold, 4), "model": "lightgbm", "feature_version": "demo",
                "other_flags_72h": len(burst), "calibration": None, "reasons": reasons,
                "other_weight": round(random.uniform(-0.5, 1), 3),
                "top_features": [{"feature": f, "value": round(random.uniform(0, 10), 4),
                                  "contribution": round(random.uniform(0.2, 3), 3), "reason": r}
                                 for f, r in [("amt", "AMOUNT_HIGH_FOR_CATEGORY"), ("u_cnt_24h", "RAPID_ACTIVITY"),
                                              ("hour", "NIGHT_TIME"), ("amt_vs_uall", "AMOUNT_HIGH_FOR_CARD")]],
            }
            action = "block_card" if prob > 0.85 else random.choice(["contact_customer", "dismiss"])
            report = {"event_type": "agent_report", "transaction_id": txn["transaction_id"], "agent_output": {
                "trans_num": txn["transaction_id"], "card": mask_card(card), "time": txn["time"],
                "merchant": txn["merchant"], "category": CATEGORIES[category], "amount": amount,
                "fraud_probability": round(prob, 4), "threshold": round(threshold, 4), "reasons": reasons,
                "summary": f"{mask_card(card)}: ${amount:,.2f} {CATEGORIES[category]} at {txn['merchant']} - "
                           f"score {prob:.2f} -> {action.replace('_', ' ')}",
                "why_flagged": f"Score {prob:.2f} (threshold {threshold:.2f}). " + "; ".join(
                    r["text"] for r in reasons) + ".",
                "investigation_findings": [
                    f"{random.randint(2, 9)} transaction(s) on the card in the previous 72 hours",
                    f"{random.randint(0, 2)} flagged transaction(s) at {txn['merchant']} in the previous 24 hours"],
                "related_transaction_ids": [], "burst_detected": attack,
                "recommended_action": action, "confidence": random.choice(["low", "medium", "high"]),
                "reasoning": "Demo report (synthetic data).", "counter_evidence": "none",
                "mode": "demo", "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "elapsed_s": round(random.uniform(2, 9), 2), "tool_calls": [],
            }}
            pending.append((now + random.uniform(2, 6), "reports", report))
        pending.append((now + random.uniform(0.2, 0.6), "predictions", event))

        due = [p for p in pending if p[0] <= now]
        pending = [p for p in pending if p[0] > now]
        for _, role, payload in sorted(due, key=lambda p: p[0]):
            board.ingest(role, json.dumps(payload).encode())
        time.sleep(random.expovariate(rate))


# ---- HTTP ----------------------------------------------------------------------------------------------------
def make_handler(board, config):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def send_body(self, body, content_type, status=200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                return self.send_body((STATIC_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
            if path == "/api/config":
                return self.send_body(json.dumps(config).encode(), "application/json")
            if path == "/api/rows":
                return self.send_body(json.dumps(board.rows()).encode(), "application/json")
            if path == "/api/status":
                return self.send_body(json.dumps(board.status_snapshot()).encode(), "application/json")
            if path == "/events":
                return self.stream_events()
            return self.send_body(b"not found", "text/plain", 404)

        def stream_events(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            q = board.subscribe()
            try:
                # Snapshot after subscribing so nothing falls between the two; the page dedupes by ID.
                self.wfile.write(f"event: snapshot\ndata: {json.dumps(board.rows())}\n\n".encode())
                self.wfile.write(f"event: status\ndata: {json.dumps(board.status_snapshot())}\n\n".encode())
                self.wfile.flush()
                last_status = time.time()
                while True:
                    chunks = []
                    try:
                        chunks.append(q.get(timeout=1))
                        while len(chunks) < 200:
                            chunks.append(q.get_nowait())
                    except queue.Empty:
                        pass
                    if time.time() - last_status >= 2:
                        chunks.append(f"event: status\ndata: {json.dumps(board.status_snapshot())}\n\n".encode())
                        last_status = time.time()
                    if chunks:
                        self.wfile.write(b"".join(chunks))
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                board.unsubscribe(q)

    return Handler


def model_threshold():
    try:
        return float(json.loads(MODEL_INFO.read_text())["threshold"])
    except (OSError, KeyError, ValueError):
        return None


def main():
    p = argparse.ArgumentParser(description="FraudWatch live dashboard")
    p.add_argument("--transactions-stream", default=os.environ.get("TRANSACTION_STREAM_NAME"),
                   help="stream stream_generator.py writes to (env TRANSACTION_STREAM_NAME)")
    p.add_argument("--predictions-stream", default=os.environ.get("OUTPUT_STREAM_NAME"),
                   help="scoring Lambda's OUTPUT_STREAM_NAME")
    p.add_argument("--reports-stream", default=os.environ.get("REPORT_STREAM_NAME"),
                   help="agent Lambda's REPORT_STREAM_NAME")
    p.add_argument("--region", default=os.environ.get("AWS_REGION", os.environ.get("AWS_DEFAULT_REGION",
                                                                                  "us-east-1")))
    p.add_argument("--start", choices=["LATEST", "TRIM_HORIZON"], default="TRIM_HORIZON",
                   help="TRIM_HORIZON replays what the streams still retain (default); LATEST shows only new data")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8080)))
    p.add_argument("--max-items", type=int, default=20000, help="transactions kept in memory")
    p.add_argument("--demo", action="store_true", help="generate synthetic events instead of reading Kinesis")
    p.add_argument("--demo-rate", type=float, default=6.0, help="demo transactions per second")
    args = p.parse_args()

    threshold = model_threshold()
    board = Board(args.max_items)
    if args.demo:
        for role in STREAM_ROLES:
            board.status[role].update(stream=f"demo-{role}", state="live")
        threading.Thread(target=demo_feed, args=(board, args.demo_rate, threshold or 0.184), daemon=True).start()
    else:
        streams = {"transactions": args.transactions_stream, "predictions": args.predictions_stream,
                   "reports": args.reports_stream}
        missing = [role for role, name in streams.items() if not name]
        if missing:
            p.error("missing stream name(s) for " + ", ".join(missing) + " (or run with --demo)")
        import boto3
        from botocore.config import Config
        client = boto3.client("kinesis", region_name=args.region,
                              config=Config(retries={"max_attempts": 5, "mode": "adaptive"}))
        for role, name in streams.items():
            threading.Thread(target=StreamReader(board, role, name, client, args.start).run, daemon=True).start()

    config = {"threshold": threshold, "demo": args.demo, "region": None if args.demo else args.region}
    server = ThreadingHTTPServer((args.host, args.port), make_handler(board, config))
    server.daemon_threads = True
    print(f"FraudWatch dashboard on http://{args.host}:{args.port}" + (" (demo data)" if args.demo else ""))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
