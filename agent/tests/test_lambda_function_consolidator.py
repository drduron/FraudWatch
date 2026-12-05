import base64
import json
import re
from decimal import Decimal

import lambda_function_consolidator as handler


class FakeTable:
    def __init__(self):
        self.items = {}

    def update_item(self, Key, UpdateExpression, ExpressionAttributeNames, ExpressionAttributeValues):
        item = self.items.setdefault(Key['transaction_id'], {'transaction_id': Key['transaction_id']})
        for name_token, value_token in re.findall(r'(#f\d+)\s*=\s*(:v\d+)', UpdateExpression):
            item[ExpressionAttributeNames[name_token]] = ExpressionAttributeValues[value_token]


def _record(payload):
    encoded = base64.b64encode(json.dumps(payload).encode('utf-8')).decode('ascii')
    return {'kinesis': {'data': encoded}}


def test_handler_merges_all_three_stream_shapes_into_one_transaction(monkeypatch):
    table = FakeTable()
    monkeypatch.setattr(handler, 'TABLE', table)
    input_event = {
        'transaction_id': 'txn-1',
        'time': '2020-06-21 22:06:39',
        'card_id': '4111111111111111',
        'amount': 24.84,
    }
    prediction_event = {
        'event_type': 'prediction',
        'prediction': {
            'transaction_id': 'txn-1',
            'time': '2020-06-21 22:06:39',
            'fraud_probability': 0.99,
            'fraud_flag': 1,
        },
        'case': {'trans_num': 'txn-1', 'reasons': []},
    }
    report_event = {
        'event_type': 'agent_report',
        'transaction_id': 'txn-1',
        'agent_output': {'trans_num': 'txn-1', 'recommended_action': 'block_card'},
    }

    result = handler.lambda_handler({
        'Records': [
            _record(input_event),
            _record(prediction_event),
            _record(report_event),
        ],
    }, None)

    assert result == {
        'processed': 3,
        'input_transactions': 1,
        'predictions': 1,
        'agent_reports': 1,
    }
    item = table.items['txn-1']
    assert item['transaction']['transaction_id'] == input_event['transaction_id']
    assert item['transaction']['amount'] == Decimal('24.84')
    assert item['prediction']['fraud_probability'] == Decimal('0.99')
    assert item['case'] == prediction_event['case']
    assert item['agent_output'] == report_event['agent_output']
    assert item['input_received'] is True
    assert item['prediction_received'] is True
    assert item['case_received'] is True
    assert item['agent_report_received'] is True


def test_prediction_without_case_does_not_remove_other_item_fields(monkeypatch):
    table = FakeTable()
    monkeypatch.setattr(handler, 'TABLE', table)

    handler.lambda_handler({
        'Records': [
            _record({'transaction_id': 'txn-2', 'time': '2020-06-21 22:06:39'}),
            _record({
                'event_type': 'prediction',
                'prediction': {'transaction_id': 'txn-2', 'fraud_probability': 0.01},
            }),
        ],
    }, None)

    item = table.items['txn-2']
    assert item['transaction']['transaction_id'] == 'txn-2'
    assert item['prediction']['fraud_probability'] == Decimal('0.01')
    assert 'case' not in item


def test_handler_rejects_case_with_mismatched_transaction_id(monkeypatch):
    table = FakeTable()
    monkeypatch.setattr(handler, 'TABLE', table)

    try:
        handler.lambda_handler({
            'Records': [_record({
                'event_type': 'prediction',
                'prediction': {'transaction_id': 'txn-1'},
                'case': {'trans_num': 'txn-2'},
            })],
        }, None)
    except ValueError as error:
        assert 'does not match' in str(error)
    else:
        raise AssertionError('Expected mismatched transaction IDs to fail')
    assert table.items == {}
