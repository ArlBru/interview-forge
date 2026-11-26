# Long-term memory for millions of sessions: bitemporal facts, supersession, isolation, bounded recall
import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE memory (
  tenant TEXT, user TEXT, subject TEXT, attribute TEXT, value TEXT,
  valid_from TEXT, valid_to TEXT,               -- when it was true in the world
  recorded_at TEXT, source TEXT,                -- when we learned it, and from where
  PRIMARY KEY (tenant, user, subject, attribute, valid_from));
CREATE INDEX by_user ON memory (tenant, user, subject);   -- partition key in a real store
""")

def write(tenant, user, subject, attribute, value, as_of, source):
    """New fact about the same (subject, attribute) closes the old one: supersede, never pile up."""
    with db:
        db.execute("""UPDATE memory SET valid_to=? WHERE tenant=? AND user=? AND subject=?
                      AND attribute=? AND valid_to IS NULL""", (as_of, tenant, user, subject, attribute))
        db.execute("INSERT INTO memory VALUES (?,?,?,?,?,?,NULL,?,?)",
                   (tenant, user, subject, attribute, value, as_of, as_of, source))

def recall(tenant, user, as_of, limit=5):
    """Only this user's facts, only those valid at as_of, and a hard cap on what enters the prompt."""
    return db.execute("""SELECT subject, attribute, value FROM memory
                         WHERE tenant=? AND user=? AND valid_from<=? AND (valid_to IS NULL OR valid_to>?)
                         ORDER BY recorded_at DESC LIMIT ?""", (tenant, user, as_of, as_of, limit)).fetchall()

write("bernoulli", "priya", "priya", "team", "household claims", "2026-01-10", "chat")
write("bernoulli", "priya", "priya", "team", "marine cargo", "2026-09-01", "chat")       # supersedes
write("bernoulli", "priya", "priya", "answer_style", "cite clause numbers", "2026-03-02", "chat")
write("other_co", "priya", "priya", "team", "motor", "2026-05-05", "chat")             # another tenant
print("now     :", recall("bernoulli", "priya", "2026-11-26"))
print("as at Jun:", recall("bernoulli", "priya", "2026-06-01"))
print("rows kept for history:", db.execute("SELECT COUNT(*) FROM memory WHERE tenant='bernoulli'").fetchone()[0])
with db: db.execute("DELETE FROM memory WHERE tenant='bernoulli' AND user='priya'")      # right to erasure
print("after erasure:", recall("bernoulli", "priya", "2026-11-26"))
