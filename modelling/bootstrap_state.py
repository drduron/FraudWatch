"""Build a compact incremental feature-state snapshot from fraudTrain.csv.

Run once from the modelling directory after training artifacts exist. Upload the resulting
pickle to the Lambda's STATE_BUCKET / STATE_KEY.
"""
import argparse
import logging
import pickle
from pathlib import Path

import config
from data import prepare, read_transactions, require_files
from streaming_features import IncrementalFeatureState


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--history",
        type=Path,
        default=config.DATA_DIR / config.TRAIN_FILE,
        help="raw CSV used to initialize the feature state",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=config.ARTIFACTS_DIR,
        help="directory containing job_buying_power.pkl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=config.ARTIFACTS_DIR / "feature_state.pkl",
        help="local path for the serialized state snapshot",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    require_files(args.history, args.artifacts_dir / "job_buying_power.pkl")

    logging.info("Reading and preparing history; this one-time step needs several GB of RAM.")
    history = prepare(read_transactions(args.history, "history"))
    history = history.sort_values(
        ["ts", "cc_num", "trans_num"], kind="stable"
    ).reset_index(drop=True)
    with open(args.artifacts_dir / "job_buying_power.pkl", "rb") as model_file:
        job_buying_power = pickle.load(model_file)

    state = IncrementalFeatureState()
    state.process_frame(
        history,
        job_buying_power,
        track_seen=False,
        emit=False,
        progress=lambda count: logging.info("Processed %s history rows", f"{count:,}"),
    )
    state.validate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as output_file:
        pickle.dump(state, output_file, protocol=pickle.HIGHEST_PROTOCOL)
    logging.info(
        "Wrote state for %s rows (%s cards, %s merchants) to %s",
        f"{len(history):,}",
        f"{len(state.cards):,}",
        f"{len(state.merchants):,}",
        args.output,
    )


if __name__ == "__main__":
    main()
