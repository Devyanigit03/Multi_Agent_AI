import sqlite3
import os
import json

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chat_memory.db")

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            sender TEXT NOT NULL, -- 'user' or 'assistant'
            text TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            meta TEXT -- JSON blob containing: agents_involved, sources, escalated
        )
    """)
    conn.commit()
    conn.close()

def save_message(session_id: str, sender: str, text: str, meta: dict = None):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    meta_str = json.dumps(meta) if meta else None
    cursor.execute(
        "INSERT INTO messages (session_id, sender, text, meta) VALUES (?, ?, ?, ?)",
        (session_id, sender, text, meta_str)
    )
    conn.commit()
    conn.close()

def get_history(session_id: str):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT sender, text, timestamp, meta FROM messages WHERE session_id = ? ORDER BY id ASC",
        (session_id,)
    )
    rows = cursor.fetchall()
    conn.close()
    
    history = []
    for row in rows:
        meta_val = None
        if row[3]:
            try:
                meta_val = json.loads(row[3])
            except Exception:
                meta_val = {}
        history.append({
            "sender": row[0],
            "text": row[1],
            "timestamp": row[2],
            "meta": meta_val
        })
    return history

# Initialize DB on import
init_db()
