"""Merge transaction, prediction, and agent events into one DynamoDB item per transaction."""
import base64
import json
import os
from datetime import datetime, timezone
from decimal import Decimal

import boto3


TABLE_NAME = os.environ.get('FINAL_DATA_TABLE', 'final-data')
AWS_REGION = os.environ.get('AWS_REGION') or os.environ.get('AWS_DEFAULT_REGION')
TABLE = boto3.resource('dynamodb', region_name=AWS_REGION).Table(TABLE_NAME)


def decode_record(record):
    encoded = record['kinesis']['data']
    return json.loads(
        base64.b64decode(encoded, validate=True).decode('utf-8'),
        parse_float=Decimal,
    )


def event_update(payload):
    """Return the shared transaction ID and only the attributes supplied by this stream."""
    if not isinstance(payload, dict):
        raise ValueError('Kinesis payload must be a JSON object')

    event_type = payload.get('event_type')
    if event_type == 'prediction':
        prediction = payload.get('prediction')
        if not isinstance(prediction, dict) or not prediction.get('transaction_id'):
            raise ValueError('Prediction event is missing its transaction_id')

        transaction_id = str(prediction['transaction_id'])
        attributes = {
            'prediction': prediction,
            'prediction_received': True,
        }
        if prediction.get('time') is not None:
            attributes['transaction_time'] = str(prediction['time'])

        case = payload.get('case')
        if case is not None:
            if not isinstance(case, dict):
                raise ValueError('Prediction event case must be an object')
            if str(case.get('trans_num')) != transaction_id:
                raise ValueError('Case transaction ID does not match its prediction')
            attributes['case'] = case
            attributes['case_received'] = True
        return transaction_id, attributes, 'prediction'

    if event_type == 'agent_report':
        transaction_id = payload.get('transaction_id')
        agent_output = payload.get('agent_output')
        if not transaction_id or not isinstance(agent_output, dict):
            raise ValueError('Agent report must include transaction_id and agent_output')
        transaction_id = str(transaction_id)
        report_id = agent_output.get('trans_num')
        if report_id is not None and str(report_id) != transaction_id:
            raise ValueError('Agent report transaction ID does not match its payload')
        attributes = {
            'agent_output': agent_output,
            'agent_report_received': True,
        }
        if agent_output.get('time') is not None:
            attributes['transaction_time'] = str(agent_output['time'])
        return transaction_id, attributes, 'agent_report'

    if event_type is not None:
        raise ValueError(f'Unsupported event_type: {event_type!r}')

    transaction_id = payload.get('transaction_id')
    if not transaction_id:
        raise ValueError('Input transaction is missing its transaction_id')
    attributes = {
        'transaction': payload,
        'input_received': True,
    }
    if payload.get('time') is not None:
        attributes['transaction_time'] = str(payload['time'])
    return str(transaction_id), attributes, 'input'


def upsert_transaction(table, transaction_id, attributes):
    values = {'updated_at': datetime.now(timezone.utc).isoformat()}
    values.update(attributes)
    names = {}
    expression_values = {}
    assignments = []

    for index, (field, value) in enumerate(values.items()):
        name_token = f'#f{index}'
        value_token = f':v{index}'
        names[name_token] = field
        expression_values[value_token] = value
        assignments.append(f'{name_token} = {value_token}')

    table.update_item(
        Key={'transaction_id': transaction_id},
        UpdateExpression='SET ' + ', '.join(assignments),
        ExpressionAttributeNames=names,
        ExpressionAttributeValues=expression_values,
    )


def lambda_handler(event, context):
    counts = {
        'processed': 0,
        'input_transactions': 0,
        'predictions': 0,
        'agent_reports': 0,
    }
    for record in event.get('Records', []):
        payload = decode_record(record)
        transaction_id, attributes, source = event_update(payload)
        upsert_transaction(TABLE, transaction_id, attributes)
        counts['processed'] += 1
        count_key = {
            'input': 'input_transactions',
            'prediction': 'predictions',
            'agent_report': 'agent_reports',
        }[source]
        counts[count_key] += 1
    return counts
