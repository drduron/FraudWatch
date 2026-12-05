"""Build the enriched case record consumed by the analyst agent."""
import calibration
import reasons
from features import CATEGORICAL_FEATURES

TOP_FEATURES = 8
FLAG_HISTORY_SECONDS = 72 * 60 * 60


def clean_merchant(name):
    """Drop the misleading 'fraud_' prefix used by every merchant in the source data."""
    return name[6:] if isinstance(name, str) and name.startswith('fraud_') else name


def prior_flag_counts(feature_state, scored_features):
    """Track recent stream flags; return None until a full 72-hour window has been observed."""
    recent = getattr(feature_state, "agent_recent_flags", None)
    if recent is None:
        recent = {}
        feature_state.agent_recent_flags = recent

    tracking_start = getattr(feature_state, "agent_flag_tracking_start_ts", None)
    counts = {}
    ordered = scored_features.sort_values(["ts", "cc_num", "trans_num"], kind="stable")
    for row in ordered.itertuples():
        ts = int(row.ts)
        if tracking_start is None:
            tracking_start = ts
            feature_state.agent_flag_tracking_start_ts = ts

        card = int(row.cc_num)
        card_flags = recent.get(card, [])
        card_flags = [flag_ts for flag_ts in card_flags if flag_ts >= ts - FLAG_HISTORY_SECONDS]
        n_other_flags = len(card_flags)
        is_complete = ts - tracking_start >= FLAG_HISTORY_SECONDS
        counts[str(row.trans_num)] = n_other_flags if is_complete else None

        if int(row.fraud_flag) == 1:
            card_flags.append(ts)
        if card_flags:
            recent[card] = card_flags
        else:
            recent.pop(card, None)

    return counts


def make_output_events(predictions, cases):
    """Pair each prediction with its optional flagged-case payload for the single output stream."""
    cases_by_id = {}
    for case in cases:
        transaction_id = str(case['trans_num'])
        if transaction_id in cases_by_id:
            raise ValueError(f'duplicate agent case for transaction {transaction_id!r}')
        cases_by_id[transaction_id] = case

    events = []
    for prediction in predictions:
        transaction_id = str(prediction['transaction_id'])
        event = {'event_type': 'prediction', 'prediction': prediction}
        case = cases_by_id.pop(transaction_id, None)
        if case is not None:
            event['case'] = case
        events.append(event)

    if cases_by_id:
        raise ValueError(f'agent cases have no matching prediction: {sorted(cases_by_id)}')
    return events


def make_cases(flagged, contrib, model, ctx, others):
    """Build one agent case per flagged feature row.

    `others` maps transaction IDs to earlier flagged transactions on the same card in the previous 72 hours.
    A value of None means the stream has not yet accumulated a complete 72-hour flag history.
    """
    cases = []
    for idx, row in flagged.iterrows():
        c = contrib.loc[idx]
        found, other = reasons.explain_row(row, c, ctx)
        top = c.drop('bias').sort_values(ascending=False).head(TOP_FEATURES)
        n_others = others.get(str(row.trans_num), 0)
        cases.append({
            'trans_num': row.trans_num,
            'cc_num': int(row.cc_num),
            'card': f'...{str(int(row.cc_num))[-4:]}',
            'time': row.trans_date_trans_time,
            'ts': int(row.ts),
            'merchant': clean_merchant(row.merchant),
            'category': row.category,
            'category_label': reasons.category_label(row.category),
            'amount': round(float(row.amt), 2),
            'fraud_probability': round(float(row.fraud_probability), 4),
            'threshold': round(float(model.threshold), 4),
            'model': model.name,
            'feature_version': model.feature_version,
            'other_flags_72h': None if n_others is None else int(n_others),
            'calibration': (
                calibration.lookup(ctx['calibration_table'], float(row.fraud_probability), n_others,
                                   model.threshold)
                if n_others is not None else None
            ),
            'reasons': found,
            'other_weight': other,
            'top_features': [
                {
                    'feature': f,
                    'value': row[f] if f in CATEGORICAL_FEATURES else round(float(row[f]), 4),
                    'contribution': round(float(v), 3),
                    'reason': reasons.FEATURE_TO_REASON.get(f, 'OTHER'),
                }
                for f, v in top.items()
            ],
        })
    return cases
