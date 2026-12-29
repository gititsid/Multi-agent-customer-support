"""Reset the demo orders and approval requests in DATABASE_URL.

DESTRUCTIVE: truncates orders, refund_requests and action_requests, then reseeds data/orders.json
so order, delivery and expected-delivery dates are relative to today again. Conversations, events,
tickets and the demo customers (data/customers.json; missing ones are added) are kept.

    uv run python scripts/reset_demo.py --yes
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import db  # noqa: E402

TABLES = ('orders', 'refund_requests', 'action_requests')


def main(argv=None):
    parser = argparse.ArgumentParser(description='Truncate demo orders and approval requests, then reseed them.')
    parser.add_argument('--yes', action='store_true', help='confirm deleting the rows in ' + ', '.join(TABLES))
    args = parser.parse_args(argv)
    if not args.yes:
        print('This deletes every row in ' + ', '.join(TABLES) + ' in DATABASE_URL and reseeds demo orders.\n'
              'Re-run with --yes to continue.', file=sys.stderr)
        return 1
    db.migrate()
    with db.connect() as c, c.transaction():
        existing = [t for t in TABLES if c.execute('SELECT to_regclass(%s) AS t', (t,)).fetchone()['t']]
        c.execute('TRUNCATE ' + ', '.join(existing))
        db.seed_orders(c)
    print('Emptied ' + ', '.join(existing) + '. Reseeded the demo orders.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
