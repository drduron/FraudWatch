# FraudWatch live dashboard

A web page that shows every transaction as it comes in, the model's verdict on it, and the agent's
recommendation for the ones the model flags. All of its data comes from the pipeline's three Kinesis streams.

![Dashboard](screenshot.png)

| Stream | Written by | What the dashboard takes from it |
|---|---|---|
| transactions | `stream_generator.py --sink kinesis --stream NAME` | the raw transaction (time, card, merchant, category, amount, location) |
| predictions | scoring Lambda, `OUTPUT_STREAM_NAME` | `fraud_probability`, `fraud_flag`, and for flagged ones the `case` (reasons, top features, calibration) |
| reports | agent Lambda, `REPORT_STREAM_NAME` | `recommended_action`, confidence, summary, findings, reasoning, counter-evidence, related transactions |

Records are joined by `transaction_id` the same way `lambda_function_consolidator.py` does, so each transaction is
one row that fills in as it moves through the pipeline: *Scoring… → Not fraud / Fraud → Investigating… →
Block card / Contact customer / Dismiss*. Kinesis delivery is at-least-once; a repeated record just updates its row.

## Run it

```bash
pip install -r dashboard/requirements.txt
python dashboard/server.py \
  --transactions-stream <transactions stream> \
  --predictions-stream  <scoring Lambda's OUTPUT_STREAM_NAME> \
  --reports-stream      <agent Lambda's REPORT_STREAM_NAME> \
  --region us-east-1
```

Open http://localhost:8080. The names can also come from `TRANSACTION_STREAM_NAME`, `OUTPUT_STREAM_NAME` and
`REPORT_STREAM_NAME`. AWS credentials are the usual boto3 ones (profile, env vars or an instance role); they need
`kinesis:ListShards`, `kinesis:GetShardIterator` and `kinesis:GetRecords` on the three streams.

Options:
- `--start TRIM_HORIZON` (default) replays everything the streams still hold, then follows new records;
  `--start LATEST` shows only records that arrive after the dashboard starts.
- `--host 0.0.0.0 --port 8080` to serve it to other machines. There is no login: only expose it on a trusted network.
- `--max-items 20000` caps how many transactions are kept in memory (oldest dropped first).
- `--demo` runs without AWS, generating synthetic records in the exact formats of the three streams.

## How it works

`server.py` (Python standard library + boto3) runs one polling reader per shard of each stream, follows
resharding, and keeps the merged rows in memory. The browser gets a snapshot and then live updates over
Server-Sent Events (`/events`); `/api/rows` and `/api/status` return the same data as JSON.
Pipeline latencies use each record's Kinesis arrival timestamp, so they stay right when records are replayed.

The dashboard reads the streams with plain `GetRecords`, so it does not take records away from the Lambdas
reading the same streams. Kinesis allows 5 `GetRecords` calls per second per shard shared by all classic
consumers; the dashboard polls each shard about once a second when it is idle.

Privacy: full card numbers are cut to the last four digits, and birth date and home coordinates are dropped,
on the server before anything reaches the browser.

## What "fraud" means on the page

*Model verdict* is the scoring Lambda's `fraud_flag` (probability ≥ the model threshold, 0.184 for the saved
LightGBM model). The true labels (`labels.jsonl`) are deliberately not on any stream, so the dashboard shows
what the system decided, not whether it was right.
