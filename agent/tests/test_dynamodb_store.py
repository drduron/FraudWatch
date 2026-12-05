from types import SimpleNamespace

from dynamodb_store import DynamoHistoryStore
from conftest import CARD_A, T0


class ConditionalCheckFailed(Exception):
    pass


class FakePaginator:
    def __init__(self, table):
        self.table = table

    def paginate(self, **kwargs):
        if kwargs.get('IndexName'):
            key = kwargs['ExpressionAttributeValues'][':partition']
            items = [item for item in self.table.items.values() if item.get('gsi1pk') == key]
        else:
            key = kwargs['ExpressionAttributeValues'][':partition']
            items = [item for item in self.table.items.values() if item.get('pk') == key]
        yield {'Items': items}


class FakeClient:
    exceptions = SimpleNamespace(ConditionalCheckFailedException=ConditionalCheckFailed)

    def __init__(self, table):
        self.table = table

    def get_paginator(self, operation_name):
        assert operation_name == 'query'
        return FakePaginator(self.table)


class FakeTable:
    name = 'agent-history'

    def __init__(self):
        self.items = {}
        self.meta = SimpleNamespace(client=FakeClient(self))

    def put_item(self, Item, ConditionExpression=None):
        key = (Item['pk'], Item['sk'])
        if key in self.items:
            raise ConditionalCheckFailed()
        self.items[key] = Item

    def get_item(self, Key, ConsistentRead=False):
        item = self.items.get((Key['pk'], Key['sk']))
        return {} if item is None else {'Item': item}


def test_prediction_storage_is_idempotent_and_does_not_store_full_card_number():
    table = FakeTable()
    store = DynamoHistoryStore(table)
    prediction = {
        'transaction_id': 'txn-1',
        'card_id': str(CARD_A),
        'time': '2020-09-13 12:26:40',
        'merchant': 'Shop A',
        'category': 'grocery_pos',
        'amount': 50.0,
        'fraud_probability': 0.99,
        'fraud_flag': 1,
    }

    assert store.put_prediction(prediction)
    assert not store.put_prediction(prediction)
    item = next(iter(table.items.values()))
    assert str(CARD_A) not in repr(item)
    assert item['card_last4'] == str(CARD_A)[-4:]
    rows = store.card_transactions(CARD_A, T0 - 1, T0 + 1)
    assert rows.trans_num.tolist() == ['txn-1']
    assert rows.cc_num.tolist() == [CARD_A]


def test_latest_report_round_trips_without_full_card_number():
    table = FakeTable()
    store = DynamoHistoryStore(table)
    report = {'trans_num': 'txn-1', 'cc_num': CARD_A, 'recommended_action': 'contact_customer'}

    store.save_report(report)

    saved = store.latest_report('txn-1')
    assert saved == {'trans_num': 'txn-1', 'recommended_action': 'contact_customer'}
