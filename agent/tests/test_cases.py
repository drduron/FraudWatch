import json
from types import SimpleNamespace

import pandas as pd

import settings  # noqa: F401
from cases import make_cases
from cases import make_output_events
from cases import prior_flag_counts
from features import NUMERIC_FEATURES


def _case_input():
    row = {feature: 0.0 for feature in NUMERIC_FEATURES}
    row.update({
        'trans_num': 'txn-1',
        'cc_num': 4111111111111111,
        'ts': 1_700_000_000,
        'trans_date_trans_time': '2023-11-14 22:13:20',
        'merchant': 'fraud_shop',
        'category': 'food_dining',
        'amt': 25.0,
        'fraud_probability': 0.3,
        'fraud_flag': 1,
        'hour': 14,
        'u_amt_cnt_all': 100,
        'u_amt_mean_all': 50.0,
        'u_amt_mean_24h': 40.0,
        'acct_age_days': 365,
        'amt_vs_cat': 0.5,
        'amt_vs_uall': 0.5,
        'amt_vs_umax': 0.5,
        'uc_cnt_all': 5,
        'uc_frac_all': 0.05,
        'um_cnt_all': 3,
        'u_night_frac_all': 0.1,
        'cat_amt_mean_all': 50.0,
        'last5_night_frac': 0.0,
    })
    features = pd.DataFrame([row])
    contributions = pd.DataFrame(
        [{**{feature: 0.0 for feature in NUMERIC_FEATURES}, 'category': 0.0, 'bias': 0.0}],
        index=features.index,
    )
    model = SimpleNamespace(threshold=0.184, name='lightgbm', feature_version='v2.1')
    context = {
        'category_fraud_rate': {'food_dining': 0.002},
        'overall_fraud_rate': 0.0058,
        'calibration_table': [],
    }
    return features, contributions, model, context


def test_make_cases_preserves_unknown_stream_history_as_unavailable():
    features, contributions, model, context = _case_input()

    cases = make_cases(features, contributions, model, context, {'txn-1': None})

    assert len(cases) == 1
    case = cases[0]
    assert case['trans_num'] == 'txn-1'
    assert case['card'] == '...1111'
    assert case['merchant'] == 'shop'
    assert case['other_flags_72h'] is None
    assert case['calibration'] is None
    json.dumps(case)


def test_make_cases_looks_up_calibration_when_history_is_known():
    features, contributions, model, context = _case_input()
    context['calibration_table'] = [{
        'score_band': '0.18-0.50',
        'other_flags_on_card_72h': False,
        'cases': 12,
        'fraud_rate': 0.5,
        'card_compromised_rate': 0.6,
    }]

    case = make_cases(features, contributions, model, context, {'txn-1': 0})[0]

    assert case['other_flags_72h'] == 0
    assert case['calibration']['cases'] == 12


def test_prior_flag_counts_warm_up_and_keep_only_the_previous_72_hours():
    state = SimpleNamespace()
    scored = pd.DataFrame([
        {'trans_num': 'first', 'cc_num': 1, 'ts': 0, 'fraud_flag': 1},
        {'trans_num': 'second', 'cc_num': 1, 'ts': 3600, 'fraud_flag': 1},
        {'trans_num': 'case', 'cc_num': 1, 'ts': 73 * 3600, 'fraud_flag': 1},
    ])

    counts = prior_flag_counts(state, scored)

    assert counts == {'first': None, 'second': None, 'case': 1}
    after_window = pd.DataFrame([
        {'trans_num': 'later', 'cc_num': 1, 'ts': 74 * 3600, 'fraud_flag': 0},
    ])
    assert prior_flag_counts(state, after_window) == {'later': 1}


def test_output_events_pair_cases_with_predictions_on_one_stream():
    predictions = [
        {'transaction_id': 'normal', 'card_id': '1', 'fraud_flag': 0},
        {'transaction_id': 'flagged', 'card_id': '2', 'fraud_flag': 1},
    ]
    case = {'trans_num': 'flagged', 'cc_num': 2, 'reasons': []}

    events = make_output_events(predictions, [case])

    assert [event['event_type'] for event in events] == ['prediction', 'prediction']
    assert events[0]['prediction'] == predictions[0]
    assert 'case' not in events[0]
    assert events[1]['prediction'] == predictions[1]
    assert events[1]['case'] == case
    json.dumps(events)
