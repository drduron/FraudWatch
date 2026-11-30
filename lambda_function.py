"""Score ordered Kinesis transactions with the saved FraudWatch LightGBM model.

Required Lambda environment variable:
    STATE_BUCKET (or legacy HISTORY_BUCKET): S3 bucket containing the bootstrapped feature state.

Optional environment variables:
    STATE_KEY: S3 key for the serialized incremental feature state
    MODEL_DIR: saved model directory (default: modelling/artifacts/lightgbm)
    JOB_BUYING_POWER_PATH: saved job buying-power model
    OUTPUT_STREAM_NAME: Kinesis stream to receive scored transactions
"""
import base64
import json
import os
import pickle
import sys
import time
from pathlib import Path

import boto3
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
MODELLING_DIR = BASE_DIR / "modelling"
sys.path.insert(0, str(MODELLING_DIR))

from data import LABEL, REQUIRED_COLUMNS, prepare  # noqa: E402
from features import (  # noqa: E402
    CATEGORICAL_FEATURES,
    FEATURE_VERSION,
    NUMERIC_FEATURES,
)
from models import load_model  # noqa: E402
from streaming_features import IncrementalFeatureState  # noqa: E402


def configured_path(variable, default):
    path = Path(os.environ.get(variable, str(default)))
    return path if path.is_absolute() else BASE_DIR / path


ARTIFACTS_DIR = configured_path("ARTIFACTS_DIR", MODELLING_DIR / "artifacts")
MODEL_DIR = configured_path("MODEL_DIR", ARTIFACTS_DIR / "lightgbm")
JOB_BUYING_POWER_PATH = configured_path(
    "JOB_BUYING_POWER_PATH", ARTIFACTS_DIR / "job_buying_power.pkl"
)
STATE_BUCKET = os.environ.get("STATE_BUCKET", os.environ.get("HISTORY_BUCKET"))
STATE_KEY = os.environ.get("STATE_KEY", "state/feature_state.pkl")
OUTPUT_STREAM_NAME = os.environ.get("OUTPUT_STREAM_NAME")

S3 = boto3.client("s3")
KINESIS = boto3.client("kinesis") if OUTPUT_STREAM_NAME else None
MODEL = load_model(MODEL_DIR)
if (MODEL.numeric, MODEL.categorical) != (NUMERIC_FEATURES, CATEGORICAL_FEATURES):
    raise RuntimeError("Saved model feature lists do not match modelling/features.py")
if MODEL.feature_version != FEATURE_VERSION:
    raise RuntimeError("Saved model feature version does not match modelling/features.py")
with JOB_BUYING_POWER_PATH.open("rb") as model_file:
    JOB_BUYING_POWER = pickle.load(model_file)


FIELD_ALIASES = {
    "trans_num": "transaction_id",
    "trans_date_trans_time": "time",
    "cc_num": "card_id",
    "amt": "amount",
    "city_pop": "city_population",
    "dob": "birth_date",
    "lat": "home_lat",
    "long": "home_long",
    "merch_lat": "merchant_lat",
    "merch_long": "merchant_long",
}


def normalize_transaction(txn):
    """Accept the source CSV column names or stream_generator's wire names."""
    if not isinstance(txn, dict):
        raise ValueError("Each Kinesis record must contain a JSON object")

    row = dict(txn)
    for column, alias in FIELD_ALIASES.items():
        if column not in row and alias in row:
            row[column] = row[alias]

    missing = [column for column in REQUIRED_COLUMNS if column not in row]
    if missing:
        raise ValueError(f"Kinesis transaction is missing required columns: {missing}")

    # Labels must not be used by the scoring path, even if a test event includes one.
    row.pop(LABEL, None)
    return {column: row[column] for column in REQUIRED_COLUMNS}


def load_feature_state():
    if not STATE_BUCKET:
        raise RuntimeError("Set the STATE_BUCKET environment variable")

    response = S3.get_object(Bucket=STATE_BUCKET, Key=STATE_KEY)
    state = pickle.load(response["Body"])
    if not isinstance(state, IncrementalFeatureState):
        raise TypeError(
            f"S3 object s3://{STATE_BUCKET}/{STATE_KEY} is not an incremental feature state"
        )
    state.validate()
    return state


def decode_records(event):
    transactions = []
    for record in event.get("Records", []):
        encoded = record["kinesis"]["data"]
        payload = json.loads(base64.b64decode(encoded).decode("utf-8"))
        transactions.append(normalize_transaction(payload))
    return transactions


def score_batch(transactions, feature_state):
    input_rows = pd.DataFrame(transactions, columns=REQUIRED_COLUMNS)
    input_ids = input_rows["trans_num"].astype(str).tolist()
    if len(set(input_ids)) != len(input_ids):
        raise ValueError("Kinesis batch contains duplicate transaction IDs")
    new_ids = [transaction_id for transaction_id in input_ids
               if transaction_id not in feature_state.seen_ids]
    input_rows["source"] = "input"

    prepared = prepare(input_rows)
    prepared = prepared.sort_values(
        ["ts", "cc_num", "trans_num"], kind="stable"
    ).reset_index(drop=True)
    input_features = feature_state.process_frame(prepared, JOB_BUYING_POWER)
    if input_features.empty:
        return [], feature_state
    probabilities = MODEL.predict_proba(input_features)

    scored = input_features[
        ["trans_num", "cc_num", "trans_date_trans_time", "merchant", "category", "amt"]
    ].copy()
    scored["fraud_probability"] = probabilities
    scored["fraud_flag"] = (probabilities >= MODEL.threshold).astype(int)
    scored = scored.set_index("trans_num").loc[new_ids].reset_index()

    predictions = []
    for row in scored.to_dict(orient="records"):
        predictions.append(
            {
                "transaction_id": str(row["trans_num"]),
                "card_id": str(row["cc_num"]),
                "time": str(row["trans_date_trans_time"]),
                "merchant": str(row["merchant"]),
                "category": str(row["category"]),
                "amount": float(row["amt"]),
                "fraud_probability": float(row["fraud_probability"]),
                "fraud_flag": int(row["fraud_flag"]),
            }
        )

    return predictions, feature_state


def publish_predictions(predictions):
    if not OUTPUT_STREAM_NAME:
        print(json.dumps({"predictions": predictions}))
        return

    for offset in range(0, len(predictions), 500):
        pending = [
            {
                "Data": json.dumps(prediction, separators=(",", ":")).encode("utf-8"),
                "PartitionKey": prediction["card_id"],
            }
            for prediction in predictions[offset : offset + 500]
        ]
        for attempt in range(3):
            response = KINESIS.put_records(
                StreamName=OUTPUT_STREAM_NAME, Records=pending
            )
            if response["FailedRecordCount"] == 0:
                pending = []
                break
            pending = [
                record
                for record, result in zip(pending, response["Records"])
                if "ErrorCode" in result
            ]
            if attempt < 2:
                time.sleep(0.2 * (attempt + 1))
        if pending:
            raise RuntimeError(
                f"Failed to publish {len(pending)} scored transaction(s) to "
                f"Kinesis stream {OUTPUT_STREAM_NAME!r}"
            )


def save_feature_state(feature_state):
    if not STATE_BUCKET:
        raise RuntimeError("Set the STATE_BUCKET environment variable")
    S3.put_object(
        Bucket=STATE_BUCKET,
        Key=STATE_KEY,
        Body=pickle.dumps(feature_state, protocol=pickle.HIGHEST_PROTOCOL),
        ContentType="application/octet-stream",
    )


def lambda_handler(event, context):
    transactions = decode_records(event)
    if not transactions:
        return {"processed": 0, "alerts": 0}

    feature_state = load_feature_state()
    predictions, updated_state = score_batch(transactions, feature_state)

    # Publish before committing state so failed publishes do not advance the stream state.
    # A retry after a successful publish may duplicate output; consumers should deduplicate IDs.
    if predictions:
        publish_predictions(predictions)
        save_feature_state(updated_state)

    return {
        "processed": len(predictions),
        "alerts": sum(prediction["fraud_flag"] for prediction in predictions),
        "threshold": float(MODEL.threshold),
    }
