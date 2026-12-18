import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'voting_system.db')
CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Votes.csv')


def create_connection():
    conn = None
    try:
        conn = sqlite3.connect(DB_PATH, timeout=15.0)
        conn.execute("PRAGMA foreign_keys = ON")
        return conn
    except Exception as e:
        print(f"Error connecting to db: {e}")
    return conn


def log_audit_event(event_type, voter_id=None, details=""):
    """Persist security and election audit events without interrupting caller flow."""
    conn = create_connection()
    if conn is None:
        return
    try:
        c = conn.cursor()
        c.execute(
            "INSERT INTO audit_logs (event_type, voter_id, details) VALUES (?, ?, ?)",
            (str(event_type), str(voter_id) if voter_id is not None else None, str(details)),
        )
        conn.commit()
    except Exception as e:
        print(f"Error writing audit log: {e}")
    finally:
        conn.close()


def get_audit_logs(limit=100):
    """Fetch most recent audit log entries."""
    conn = create_connection()
    if conn is None:
        return []
    try:
        c = conn.cursor()
        c.execute(
            "SELECT log_id, event_type, voter_id, details, timestamp FROM audit_logs ORDER BY log_id DESC LIMIT ?",
            (int(limit),),
        )
        return c.fetchall()
    except Exception as e:
        print(f"Error reading audit logs: {e}")
        return []
    finally:
        conn.close()


def setup_database():
    conn = create_connection()
    if conn is not None:
        try:
            c = conn.cursor()
            c.execute("""
                CREATE TABLE IF NOT EXISTS voters (
                    voter_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    face_encoding_path TEXT,
                    has_voted INTEGER DEFAULT 0,
                    biometric_hash TEXT
                )
            """)
            c.execute("PRAGMA table_info(voters)")
            voter_cols = [column[1] for column in c.fetchall()]
            if 'biometric_hash' not in voter_cols:
                c.execute("ALTER TABLE voters ADD COLUMN biometric_hash TEXT")

            c.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS idx_voters_biometric_hash
                ON voters (biometric_hash)
                WHERE biometric_hash IS NOT NULL
            """)

            c.execute("""
                CREATE TABLE IF NOT EXISTS votes (
                    vote_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    voter_id TEXT NOT NULL UNIQUE,
                    party_name TEXT NOT NULL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    voter_name TEXT,
                    date TEXT,
                    time TEXT,
                    FOREIGN KEY (voter_id) REFERENCES voters (voter_id)
                )
            """)

            c.execute("PRAGMA table_info(votes)")
            columns = [column[1] for column in c.fetchall()]
            if 'voter_name' not in columns:
                c.execute("ALTER TABLE votes ADD COLUMN voter_name TEXT")
            if 'date' not in columns:
                c.execute("ALTER TABLE votes ADD COLUMN date TEXT")
            if 'time' not in columns:
                c.execute("ALTER TABLE votes ADD COLUMN time TEXT")

            c.execute("""
                CREATE TABLE IF NOT EXISTS audit_logs (
                    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    voter_id TEXT,
                    details TEXT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)

            conn.commit()
        except Exception as e:
            print(f"Error creating tables: {e}")
        finally:
            conn.close()


def find_voter_case_insensitive(voter_id):
    """Find an existing voter ignoring surrounding whitespace and letter case."""
    clean_id = (voter_id or "").strip()
    if not clean_id:
        return None
    conn = create_connection()
    if conn:
        try:
            c = conn.cursor()
            c.execute(
                "SELECT voter_id, name, face_encoding_path, has_voted FROM voters WHERE LOWER(TRIM(voter_id)) = LOWER(?)",
                (clean_id,),
            )
            return c.fetchone()
        except Exception as e:
            print(f"Error searching voter: {e}")
        finally:
            conn.close()
    return None


def find_voter_by_biometric_hash(biometric_hash):
    """Check if a biometric hash is already registered to an existing voter."""
    if not biometric_hash:
        return None
    conn = create_connection()
    if conn:
        try:
            c = conn.cursor()
            c.execute(
                "SELECT voter_id, name, has_voted FROM voters WHERE biometric_hash = ?",
                (biometric_hash,),
            )
            return c.fetchone()
        except Exception as e:
            print(f"Error checking biometric hash: {e}")
        finally:
            conn.close()
    return None


def register_voter(voter_id, name, face_encoding_path, biometric_hash=None):
    clean_id = (voter_id or "").strip()
    clean_name = (name or "").strip()
    if not clean_id or not clean_name:
        return False

    # Prevent overwriting existing voter or resetting has_voted
    existing = find_voter_case_insensitive(clean_id)
    if existing:
        log_audit_event("DUPLICATE_REG_BLOCKED", clean_id, f"Voter ID already registered as {existing[0]}")
        return False

    if biometric_hash:
        dup_bio = find_voter_by_biometric_hash(biometric_hash)
        if dup_bio:
            log_audit_event("DUPLICATE_FACE_REG_BLOCKED", clean_id, f"Biometric hash matched existing voter {dup_bio[0]}")
            return False

    conn = create_connection()
    success = False
    if conn:
        try:
            c = conn.cursor()
            c.execute(
                "INSERT INTO voters (voter_id, name, face_encoding_path, has_voted, biometric_hash) VALUES (?, ?, ?, 0, ?)",
                (clean_id, clean_name, face_encoding_path, biometric_hash),
            )
            c.execute(
                "INSERT INTO audit_logs (event_type, voter_id, details) VALUES (?, ?, ?)",
                ("VOTER_REGISTERED", clean_id, f"Registered voter {clean_name}"),
            )
            conn.commit()
            success = True
        except sqlite3.IntegrityError as e:
            print(f"Integrity error registering voter: {e}")
            conn.rollback()
            log_audit_event("DUPLICATE_REG_BLOCKED", clean_id, str(e))
        except Exception as e:
            print(f"Error registering user: {e}")
            conn.rollback()
        finally:
            conn.close()
    return success


def get_voter(voter_id):
    clean_id = (voter_id or "").strip()
    if not clean_id:
        return None
    conn = create_connection()
    if conn:
        try:
            c = conn.cursor()
            c.execute(
                "SELECT voter_id, name, face_encoding_path, has_voted FROM voters WHERE voter_id = ?",
                (clean_id,),
            )
            return c.fetchone()
        except Exception as e:
            print(f"Error fetching voter: {e}")
        finally:
            conn.close()
    return None


def check_login(voter_id, name):
    clean_id = (voter_id or "").strip()
    clean_name = (name or "").strip()
    if not clean_id or not clean_name:
        return False
    voter = get_voter(clean_id)
    if voter and voter[1].strip().lower() == clean_name.lower():
        return True
    return False


def has_voted(voter_id):
    clean_id = (voter_id or "").strip()
    if not clean_id:
        return False

    voter = get_voter(clean_id)
    if voter and voter[3] == 1:
        return True

    conn = create_connection()
    if conn:
        try:
            c = conn.cursor()
            c.execute("SELECT 1 FROM votes WHERE voter_id = ?", (clean_id,))
            if c.fetchone():
                return True
        except Exception as e:
            print(f"Error checking votes table: {e}")
        finally:
            conn.close()

    return False


def cast_vote(voter_id, voter_name, party_name, date_str, time_str):
    clean_id = (voter_id or "").strip()
    clean_name = (voter_name or "").strip()
    clean_party = (party_name or "").strip()
    if not clean_id or not clean_name or not clean_party:
        return False

    conn = create_connection()
    success = False
    if conn:
        try:
            c = conn.cursor()
            # Exclusive transaction prevents concurrent multi-tab / double-click race conditions
            c.execute("BEGIN IMMEDIATE")

            c.execute("SELECT name, has_voted FROM voters WHERE voter_id = ?", (clean_id,))
            voter_row = c.fetchone()
            if not voter_row:
                conn.rollback()
                log_audit_event("INVALID_VOTE_BLOCKED", clean_id, "Unregistered voter_id attempted to vote")
                return False

            if voter_row[0].strip().lower() != clean_name.lower():
                conn.rollback()
                log_audit_event("IMPERSONATION_BLOCKED", clean_id, "Voter name mismatch during cast_vote")
                return False

            c.execute("SELECT 1 FROM votes WHERE voter_id = ?", (clean_id,))
            already_in_votes = c.fetchone() is not None
            if voter_row[1] == 1 or already_in_votes:
                conn.rollback()
                log_audit_event("DUPLICATE_VOTE_BLOCKED", clean_id, "Blocked duplicate vote attempt at DB layer")
                return False

            c.execute(
                "UPDATE voters SET has_voted = 1 WHERE voter_id = ? AND has_voted = 0",
                (clean_id,),
            )
            if c.rowcount != 1:
                conn.rollback()
                log_audit_event("DUPLICATE_VOTE_BLOCKED", clean_id, "Atomic has_voted guard blocked duplicate vote")
                return False

            c.execute(
                """
                INSERT INTO votes (voter_id, voter_name, party_name, date, time)
                VALUES (?, ?, ?, ?, ?)
                """,
                (clean_id, voter_row[0], clean_party, date_str, time_str),
            )
            c.execute(
                "INSERT INTO audit_logs (event_type, voter_id, details) VALUES (?, ?, ?)",
                ("VOTE_CAST", clean_id, f"Vote recorded for {clean_party}"),
            )
            conn.commit()
            success = True
        except sqlite3.IntegrityError as e:
            print(f"Integrity error blocking duplicate vote: {e}")
            conn.rollback()
            log_audit_event("DUPLICATE_VOTE_BLOCKED", clean_id, str(e))
        except Exception as e:
            print(f"Error casting vote: {e}")
            conn.rollback()
        finally:
            conn.close()
    return success


def get_all_voters():
    conn = create_connection()
    voters = []
    if conn:
        try:
            c = conn.cursor()
            c.execute("SELECT voter_id, name, has_voted FROM voters")
            voters = c.fetchall()
        except Exception as e:
            print(f"Error fetching all voters: {e}")
        finally:
            conn.close()
    return voters


def delete_voter(voter_id):
    clean_id = (voter_id or "").strip()
    if not clean_id:
        return False
    conn = create_connection()
    success = False
    if conn:
        try:
            c = conn.cursor()
            c.execute("DELETE FROM votes WHERE voter_id = ?", (clean_id,))
            c.execute("DELETE FROM voters WHERE voter_id = ?", (clean_id,))
            if c.rowcount > 0:
                c.execute(
                    "INSERT INTO audit_logs (event_type, voter_id, details) VALUES (?, ?, ?)",
                    ("VOTER_DELETED", clean_id, "Deleted voter profile and vote record"),
                )
                conn.commit()
                success = True
            else:
                conn.rollback()
        except Exception as e:
            print(f"Error deleting voter: {e}")
            conn.rollback()
        finally:
            conn.close()
    return success


def get_vote_counts():
    conn = create_connection()
    counts = {}
    if conn:
        try:
            c = conn.cursor()
            c.execute("SELECT party_name, COUNT(*) FROM votes GROUP BY party_name")
            results = c.fetchall()
            counts = dict(results)
        except Exception as e:
            print(f"Error getting vote counts: {e}")
        finally:
            conn.close()
    return counts


def reset_all_votes():
    conn = create_connection()
    success = False
    if conn:
        try:
            c = conn.cursor()
            c.execute("DELETE FROM votes")
            c.execute("UPDATE voters SET has_voted = 0")
            c.execute(
                "INSERT INTO audit_logs (event_type, voter_id, details) VALUES (?, ?, ?)",
                ("VOTES_RESET", None, "Admin reset all voting records"),
            )
            conn.commit()
            success = True
        except Exception as e:
            print(f"Error resetting votes: {e}")
            conn.rollback()
        finally:
            conn.close()
    return success


if __name__ == '__main__':
    setup_database()
    print("Database setup complete.")
