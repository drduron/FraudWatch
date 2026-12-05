import base64
import json

import lambda_function_model as handler


class FakeStore:
    def __init__(self):
        self.predictions = []
        self.reports = {}

    def put_prediction(self, prediction):
        self.predictions.append(prediction)

    def latest_report(self, transaction_id):
        return self.reports.get(transaction_id)

    def save_report(self, report):
        self.reports[report['trans_num']] = {
            key: value for key, value in report.items() if key != 'cc_num'
        }


class FakeInvestigator:
    def __init__(self, store):
        self.store = store
        self.calls = []

    def investigate(self, case):
        self.calls.append(case)
        return {
            'trans_num': case['trans_num'],
            'cc_num': case['cc_num'],
            'recommended_action': 'contact_customer',
        }


def _record(event):
    encoded = base64.b64encode(json.dumps(event).encode('utf-8')).decode('ascii')
    return {'kinesis': {'data': encoded}}


def _prediction(transaction_id, flagged):
    return {
        'transaction_id': transaction_id,
        'card_id': '4111111111111111',
        'time': '2020-09-13 12:26:40',
        'merchant': 'Shop A',
        'category': 'grocery_pos',
        'amount': 50.0,
        'fraud_probability': 0.99 if flagged else 0.01,
        'fraud_flag': int(flagged),
    }


def _output_event(transaction_id, flagged):
    event = {'event_type': 'prediction', 'prediction': _prediction(transaction_id, flagged)}
    if flagged:
        event['case'] = {'trans_num': transaction_id, 'cc_num': 4111111111111111}
    return event


def test_handler_persists_all_predictions_but_investigates_only_cases(monkeypatch):
    store = FakeStore()
    investigator = FakeInvestigator(store)
    reports = []
    monkeypatch.setattr(handler, 'create_store', lambda: store)
    monkeypatch.setattr(handler, 'create_investigator', lambda unused_store: investigator)
    monkeypatch.setattr(handler, 'publish_reports', reports.extend)

    result = handler.lambda_handler({
        'Records': [
            _record(_output_event('normal-1', False)),
            _record(_output_event('flagged-1', True)),
        ],
    }, None)

    assert result == {'processed': 2, 'investigated': 1, 'reports': 1}
    assert [row['transaction_id'] for row in store.predictions] == ['normal-1', 'flagged-1']
    assert [case['trans_num'] for case in investigator.calls] == ['flagged-1']
    assert [report['trans_num'] for report in reports] == ['flagged-1']


def test_handler_reuses_saved_report_on_redelivery(monkeypatch):
    store = FakeStore()
    investigator = FakeInvestigator(store)
    published = []
    monkeypatch.setattr(handler, 'create_store', lambda: store)
    monkeypatch.setattr(handler, 'create_investigator', lambda unused_store: investigator)
    monkeypatch.setattr(handler, 'publish_reports', published.extend)
    event = _record(_output_event('flagged-1', True))

    handler.lambda_handler({'Records': [event]}, None)
    result = handler.lambda_handler({'Records': [event]}, None)

    assert result['reports'] == 1
    assert len(investigator.calls) == 1
    assert len(published) == 2
    assert 'cc_num' not in published[1]


def test_decode_events_rejects_case_for_unflagged_prediction():
    event = _output_event('normal-1', False)
    event['case'] = {'trans_num': 'normal-1'}

    try:
        handler.decode_events({'Records': [_record(event)]})
    except ValueError as error:
        assert 'Only flagged predictions' in str(error)
    else:
        raise AssertionError('Expected an invalid case/prediction pair to fail')
