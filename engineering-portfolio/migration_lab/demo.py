"""Rehearse a reversible schema expansion on synthetic SQLite data."""

import sqlite3


def snapshot(db):
    return db.execute("SELECT id, name FROM customers ORDER BY id").fetchall()


def seed(db):
    with db:
        db.execute("CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT NOT NULL)")
        db.executemany("INSERT INTO customers VALUES (?,?)", [(1, "Ada"), (2, "Lin")])


def upgrade(db, inject_failure=False):
    if db.in_transaction:
        raise ValueError("migration requires a clean transaction")
    db.execute("BEGIN IMMEDIATE")
    try:
        before = snapshot(db)
        db.execute("ALTER TABLE customers ADD COLUMN display_name TEXT")
        db.execute("UPDATE customers SET display_name=name")
        if inject_failure:
            raise RuntimeError("simulated failed verification")
        after = snapshot(db)
        if (
            before != after
            or db.execute(
                "SELECT COUNT(*) FROM customers WHERE display_name IS NULL OR display_name != name"
            ).fetchone()[0]
        ):
            raise RuntimeError("verification failed")
        db.commit()
    except Exception:
        db.rollback()
        raise


def downgrade(db):
    if db.in_transaction:
        raise ValueError("migration requires a clean transaction")
    db.execute("BEGIN IMMEDIATE")
    try:
        if db.execute(
            "SELECT COUNT(*) FROM customers WHERE display_name IS NULL OR display_name != name"
        ).fetchone()[0]:
            raise RuntimeError("rollback unsafe: display_name diverged")
        db.execute("ALTER TABLE customers DROP COLUMN display_name")
        db.commit()
    except Exception:
        db.rollback()
        raise


def main():
    with sqlite3.connect(":memory:") as db:
        seed(db)
        before = snapshot(db)
        try:
            upgrade(db, inject_failure=True)
        except RuntimeError:
            assert snapshot(db) == before
            assert [r[1] for r in db.execute("PRAGMA table_info(customers)")] == ["id", "name"]
            print("Injected failure rolled back")
        upgrade(db)
        print("Verified upgraded rows:", db.execute("SELECT * FROM customers").fetchall())
        downgrade(db)
        assert snapshot(db) == before
        print("Verified downgrade preserved original rows")


if __name__ == "__main__":
    main()
