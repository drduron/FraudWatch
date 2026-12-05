"""DynamoDB-backed transaction history and report storage for the agent Lambda."""
import hashlib
import json
from datetime import datetime, timezone
from decimal import Decimal

import pandas as pd
from boto3.dynamodb.conditions import Attr


TRANSACTION_COLUMNS = [
    'trans_num', 'cc_num', 'ts', 'trans_date_trans_time', 'merchant', 'category',
    'amt', 'fraud_probability', 'fraud_flag', 'card',
]


def _card_key(card_id):
    digest = hashlib.sha256(str(int(card_id)).encode('utf-8')).hexdigest()
    return f'CARD#{digest}'


def _timestamp(value):
    parsed = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.timestamp())


def _txn_sort_key(ts, transaction_id):
    return f'TXN#{int(ts):010d}#{transaction_id}'


class DynamoHistoryStore:
    """Implements the history methods used by CaseTools against one DynamoDB table.

    The table uses pk/sk as its primary key and gsi1pk/gsi1sk for merchant activity.
    """

    def __init__(self, table, merchant_index='merchant-index'):
        self.table = table
        self.merchant_index = merchant_index
        self._query_paginator = table.meta.client.get_paginator('query')
        self._client_exceptions = table.meta.client.exceptions

    def put_prediction(self, prediction):
        required = (
            'transaction_id', 'card_id', 'time', 'merchant', 'category',
            'amount', 'fraud_probability', 'fraud_flag',
        )
        missing = [key for key in required if key not in prediction]
        if missing:
            raise ValueError(f'prediction is missing fields: {missing}')

        transaction_id = str(prediction['transaction_id'])
        card_id = str(int(prediction['card_id']))
        ts = _timestamp(prediction['time'])
        sort_key = _txn_sort_key(ts, transaction_id)
        item = {
            'pk': _card_key(card_id),
            'sk': sort_key,
            'record_type': 'TRANSACTION',
            'transaction_id': transaction_id,
            'ts': ts,
            'time': str(prediction['time']),
            'card_last4': card_id[-4:],
            'merchant': str(prediction['merchant']),
            'category': str(prediction['category']),
            'amount': Decimal(str(prediction['amount'])),
            'fraud_probability': Decimal(str(prediction['fraud_probability'])),
            'fraud_flag': int(prediction['fraud_flag']),
            'gsi1pk': f'MERCHANT#{prediction["merchant"]}',
            'gsi1sk': sort_key,
        }
        try:
            self.table.put_item(
                Item=item,
                ConditionExpression=Attr('pk').not_exists(),
            )
        except self._client_exceptions.ConditionalCheckFailedException:
            return False
        return True

    def card_transactions(self, cc_num, since_ts, until_ts):
        items = self._query(
            partition_key=_card_key(cc_num),
            sort_start=_txn_sort_key(max(0, since_ts), ''),
            sort_end=_txn_sort_key(until_ts, '\uffff'),
        )
        return self._frame(items, cc_num=cc_num)

    def card_profile(self, cc_num, until_ts):
        rows = self._query(
            partition_key=_card_key(cc_num),
            sort_start='TXN#0000000000#',
            sort_end=_txn_sort_key(until_ts, '\uffff'),
        )
        history = self._frame(rows, cc_num=cc_num)
        profile = {
            'card': f'...{str(int(cc_num))[-4:]}',
            'transactions_seen': int(len(history)),
        }
        if history.empty:
            return profile

        times = pd.to_datetime(history.ts, unit='s', utc=True)
        amounts = history.amt.astype(float)
        last_30_days = history[history.ts > until_ts - 30 * 86400]
        categories = history.category.value_counts(normalize=True).head(5)
        profile.update({
            'first_seen': times.iloc[0].strftime('%Y-%m-%d %H:%M:%S'),
            'days_of_history': round((until_ts - int(history.ts.iloc[0])) / 86400, 1),
            'amount_mean': round(float(amounts.mean()), 2),
            'amount_median': round(float(amounts.median()), 2),
            'amount_p95': round(float(amounts.quantile(0.95)), 2),
            'amount_max': round(float(amounts.max()), 2),
            'night_share': round(float(times.dt.hour.isin({22, 23, 0, 1, 2, 3}).mean()), 3),
            'transactions_per_day_last_30d': round(len(last_30_days) / 30, 2),
            'top_categories': {name: round(float(rate), 3) for name, rate in categories.items()},
            'merchants_used': int(history.merchant.nunique()),
        })
        return profile

    def merchant_activity(self, merchant, since_ts, until_ts):
        items = self._query(
            partition_key=f'MERCHANT#{merchant}',
            sort_start=_txn_sort_key(max(0, since_ts), ''),
            sort_end=_txn_sort_key(until_ts, '\uffff'),
            index_name=self.merchant_index,
        )
        return self._frame(items)

    def card_decisions(self, cc_num, before_ts):
        items = self._query(
            partition_key=_card_key(cc_num),
            sort_start='DECISION#',
            sort_end='DECISION#\uffff',
        )
        return [
            {
                'transaction_time': item['transaction_time'],
                'amount': float(item['amount']),
                'merchant': item['merchant'],
                'label': item['label'],
                'action': item['action'],
                'notes': item.get('notes', ''),
            }
            for item in items
            if int(item['case_ts']) < before_ts
        ]

    def latest_report(self, transaction_id):
        response = self.table.get_item(
            Key={'pk': f'CASE#{transaction_id}', 'sk': 'REPORT'},
            ConsistentRead=True,
        )
        item = response.get('Item')
        return json.loads(item['report_json']) if item else None

    def save_report(self, report):
        safe_report = {key: value for key, value in report.items() if key != 'cc_num'}
        self.table.put_item(Item={
            'pk': f'CASE#{report["trans_num"]}',
            'sk': 'REPORT',
            'record_type': 'REPORT',
            'report_json': json.dumps(safe_report, separators=(',', ':')),
        })

    def _query(self, partition_key, sort_start, sort_end, index_name=None):
        key_name = 'gsi1pk' if index_name else 'pk'
        sort_name = 'gsi1sk' if index_name else 'sk'
        parameters = {
            'TableName': self.table.name,
            'KeyConditionExpression': f'#{key_name} = :partition AND #{sort_name} BETWEEN :start AND :end',
            'ExpressionAttributeNames': {'#' + key_name: key_name, '#' + sort_name: sort_name},
            'ExpressionAttributeValues': {
                ':partition': partition_key,
                ':start': sort_start,
                ':end': sort_end,
            },
            'ScanIndexForward': True,
        }
        if index_name:
            parameters['IndexName'] = index_name

        items = []
        for page in self._query_paginator.paginate(**parameters):
            items.extend(page.get('Items', []))
        return items

    @staticmethod
    def _frame(items, cc_num=None):
        rows = []
        for item in items:
            card = f'...{item["card_last4"]}'
            rows.append({
                'trans_num': item['transaction_id'],
                'cc_num': int(cc_num) if cc_num is not None else int(item['pk'][5:], 16),
                'ts': int(item['ts']),
                'trans_date_trans_time': item['time'],
                'merchant': item['merchant'],
                'category': item['category'],
                'amt': float(item['amount']),
                'fraud_probability': float(item['fraud_probability']),
                'fraud_flag': int(item['fraud_flag']),
                'card': card,
            })
        frame = pd.DataFrame(rows, columns=TRANSACTION_COLUMNS)
        if not frame.empty:
            frame = frame.sort_values(['ts', 'trans_num'], kind='stable').reset_index(drop=True)
        return frame
