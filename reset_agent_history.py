import argparse

import boto3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", required=True, help="DynamoDB history table name")
    parser.add_argument("--region", default="us-east-1")
    args = parser.parse_args()

    confirmation = input(
        f"Delete every item in {args.table!r}? Type the table name to confirm: "
    )
    if confirmation != args.table:
        print("Cancelled.")
        return 1

    table = boto3.resource("dynamodb", region_name=args.region).Table(args.table)
    scan_args = {
        "ProjectionExpression": "#pk, #sk",
        "ExpressionAttributeNames": {"#pk": "pk", "#sk": "sk"},
    }
    deleted = 0

    with table.batch_writer() as batch:
        while True:
            page = table.scan(**scan_args)
            for item in page.get("Items", []):
                batch.delete_item(Key={"pk": item["pk"], "sk": item["sk"]})
                deleted += 1

            last_key = page.get("LastEvaluatedKey")
            if not last_key:
                break
            scan_args["ExclusiveStartKey"] = last_key

    print(f"Deleted {deleted} items from {args.table!r}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())