# Exactly-once EFFECTS from at-least-once delivery: idempotency keys + a transactional outbox
import random, sqlite3
random.seed(39)
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE steps    (workflow TEXT, step TEXT, result TEXT, PRIMARY KEY (workflow, step));
CREATE TABLE outbox   (key TEXT PRIMARY KEY, payload TEXT, sent INTEGER DEFAULT 0);
CREATE TABLE payments (key TEXT PRIMARY KEY, amount REAL);   -- the external system, dedupes on key
""")

class Crash(Exception): ...

def run_step(wf, step, fn):
    """Checkpointed step: if it already committed, replay the stored result, don't redo it."""
    row = db.execute("SELECT result FROM steps WHERE workflow=? AND step=?", (wf, step)).fetchone()
    if row: return row[0]
    result = fn()
    with db:                                                      # ONE transaction: state + intent
        db.execute("INSERT INTO steps VALUES (?,?,?)", (wf, step, result))
        if step == "decide" and result == "pay":
            db.execute("INSERT OR IGNORE INTO outbox (key, payload) VALUES (?,?)", (f"{wf}:pay", "1200.00"))
    return result

SENDS = [0]
def relay():
    """Separate worker: delivers outbox rows at least once; the receiver dedupes by key."""
    for key, payload in db.execute("SELECT key, payload FROM outbox WHERE sent=0").fetchall():
        if random.random() < 0.3: raise Crash("relay died after sending, before marking")
        SENDS[0] += 1
        db.execute("INSERT OR IGNORE INTO payments VALUES (?,?)", (key, float(payload)))  # idempotent
        if random.random() < 0.3: raise Crash("crash between send and mark")
        with db: db.execute("UPDATE outbox SET sent=1 WHERE key=?", (key,))

def workflow(wf):
    run_step(wf, "assess", lambda: "low_risk")
    if random.random() < 0.3: raise Crash("worker died mid-workflow")
    run_step(wf, "decide", lambda: "pay")

for wf in [f"CLM-{i}" for i in range(200)]:
    for attempt in range(20):                                     # the queue redelivers until done
        try: workflow(wf); break
        except Crash: pass
while db.execute("SELECT COUNT(*) FROM outbox WHERE sent=0").fetchone()[0]:  # relay restarts
    try: relay()
    except Crash: pass
paid = db.execute("SELECT COUNT(*), COUNT(DISTINCT key) FROM payments").fetchone()
print(f"payment messages sent {SENDS[0]} (redeliveries happen) ->", end=" ")
print(f"workflows 200 | payments {paid[0]} | distinct {paid[1]} | duplicates {paid[0] - paid[1]}")
print("outbox undelivered:", db.execute("SELECT COUNT(*) FROM outbox WHERE sent=0").fetchone()[0])
