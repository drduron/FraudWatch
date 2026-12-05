"""Investigate flagged prediction events and publish agent reports to Kinesis."""
import base64
import json
import os
import sys
import time

import boto3


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
AGENT_DIR = os.path.join(BASE_DIR, 'agent')
if AGENT_DIR not in sys.path:
    sys.path.insert(0, AGENT_DIR)

from agent import Investigator  # noqa: E402
from dynamodb_store import DynamoHistoryStore  # noqa: E402


AGENT_HISTORY_TABLE = os.environ.get('AGENT_HISTORY_TABLE')
REPORT_STREAM_NAME = os.environ.get('REPORT_STREAM_NAME')
AGENT_MODE = os.environ.get('AGENT_MODE', 'claude')


def decode_events(event):
    """Decode and validate the scoring Lambda's Kinesis output records."""
    events = []
    for record in event.get('Records', []):
        encoded = record['kinesis']['data']
        output_event = json.loads(base64.b64decode(encoded).decode('utf-8'))
        if not isinstance(output_event, dict) or output_event.get('event_type') != 'prediction':
            raise ValueError('Each input record must be a prediction event')
        prediction = output_event.get('prediction')
        if not isinstance(prediction, dict) or not prediction.get('transaction_id'):
            raise ValueError('Prediction event is missing its transaction_id')
        case = output_event.get('case')
        if case is not None:
            if not isinstance(case, dict):
                raise ValueError('Prediction event case must be an object')
            if str(case.get('trans_num')) != str(prediction['transaction_id']):
                raise ValueError('Case transaction ID does not match its prediction')
            if int(prediction.get('fraud_flag', 0)) != 1:
                raise ValueError('Only flagged predictions may include a case')
        events.append(output_event)
    return events


def create_store():
    if not AGENT_HISTORY_TABLE:
        raise RuntimeError('Set the AGENT_HISTORY_TABLE environment variable')
    table = boto3.resource('dynamodb').Table(AGENT_HISTORY_TABLE)
    return DynamoHistoryStore(table)


def create_investigator(store):
    if AGENT_MODE not in ('claude', 'rules'):
        raise ValueError("AGENT_MODE must be 'claude' or 'rules'")
    return Investigator(store, mode=AGENT_MODE)


def _public_report(report):
    return {key: value for key, value in report.items() if key != 'cc_num'}


def publish_reports(reports):
    if not reports:
        return
    if not REPORT_STREAM_NAME:
        raise RuntimeError('Set the REPORT_STREAM_NAME environment variable')

    client = boto3.client('kinesis')
    events = [
        {
            'Data': json.dumps(
                {
                    'event_type': 'agent_report',
                    'transaction_id': str(report['trans_num']),
                    'agent_output': _public_report(report),
                },
                separators=(',', ':'),
            ).encode('utf-8'),
            'PartitionKey': str(report['trans_num']),
        }
        for report in reports
    ]

    for offset in range(0, len(events), 500):
        pending = events[offset:offset + 500]
        for attempt in range(3):
            response = client.put_records(StreamName=REPORT_STREAM_NAME, Records=pending)
            if response['FailedRecordCount'] == 0:
                pending = []
                break
            pending = [
                record
                for record, result in zip(pending, response['Records'])
                if 'ErrorCode' in result
            ]
            if attempt < 2:
                time.sleep(0.2 * (attempt + 1))
        if pending:
            raise RuntimeError(
                f'Failed to publish {len(pending)} agent report(s) to Kinesis stream '
                f'{REPORT_STREAM_NAME!r}'
            )


def lambda_handler(event, context):
    output_events = decode_events(event)
    if not output_events:
        return {'processed': 0, 'investigated': 0, 'reports': 0}

    store = create_store()
    for output_event in output_events:
        store.put_prediction(output_event['prediction'])

    cases = {}
    for output_event in output_events:
        case = output_event.get('case')
        if case is None:
            continue
        transaction_id = str(case['trans_num'])
        previous = cases.get(transaction_id)
        if previous is not None and previous != case:
            raise ValueError(f'Conflicting cases for transaction {transaction_id!r}')
        cases[transaction_id] = case

    reports = []
    investigator = None
    for transaction_id, case in cases.items():
        report = store.latest_report(transaction_id)
        if report is None:
            if investigator is None:
                investigator = create_investigator(store)
            report = investigator.investigate(case)
            store.save_report(report)
        reports.append(report)

    publish_reports(reports)
    return {
        'processed': len(output_events),
        'investigated': len(cases),
        'reports': len(reports),
    }