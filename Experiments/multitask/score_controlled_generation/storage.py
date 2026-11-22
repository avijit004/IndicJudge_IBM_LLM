"""Deterministic hashes, exclusive writers, and crash-safe UTF-8 exports."""
import csv
import fcntl
import hashlib
import json
import os
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

csv.field_size_limit(32 * 1024 * 1024)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def output_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with Path(str(path) + '.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f'Another process is writing {path}') from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def atomic_write(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', newline='',
                                         dir=path.parent, delete=False) as handle:
            temporary = handle.name
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def atomic_json(path, value):
    atomic_write(path, lambda f: json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False))


def atomic_rows(path, fields, rows):
    def write(handle):
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    atomic_write(path, write)


def read_rows(path, fields):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle, strict=True)
        if reader.fieldnames != fields:
            raise ValueError(f'Unexpected CSV header in {path}')
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f'Malformed CSV in {path}; no data changed')
    return rows


def checkpoint_rows(path):
    """Read the authoritative transactional checkpoint without modifying it."""
    path = Path(path)
    if not path.exists():
        return None
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as connection:
        return [json.loads(row[0]) for row in connection.execute(
            'SELECT data_json FROM responses ORDER BY rowid')]


def open_checkpoint(path, rows):
    connection = sqlite3.connect(path)
    try:
        connection.execute('PRAGMA synchronous=FULL')
        connection.execute('CREATE TABLE IF NOT EXISTS responses (evaluation_id TEXT PRIMARY KEY, data_json TEXT NOT NULL)')
        # Bootstrap from a validated CSV only when there is no checkpoint yet.
        if connection.execute('SELECT COUNT(*) FROM responses').fetchone()[0] == 0:
            with connection:
                connection.executemany('INSERT INTO responses VALUES (?, ?)',
                                       [(r['evaluation_id'], canonical(r)) for r in rows])
        return connection
    except Exception:
        connection.close()
        raise


def save_checkpoint(connection, row):
    with connection:
        connection.execute('INSERT INTO responses VALUES (?, ?)',
                           (row['evaluation_id'], canonical(row)))
