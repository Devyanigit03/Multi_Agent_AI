import unittest
import os
import json
import sqlite3
from fastapi.testclient import TestClient

import database as db
import agents
from main import app

class TestMultiAgentSystem(unittest.TestCase):
    def setUp(self):
        # Use TestClient for FastAPI endpoints
        self.client = TestClient(app)
        # Verify db is initialized
        db.init_db()

    def test_intent_classification(self):
        """Verifies correct classification routing for intent combinations."""
        # 1. Billing and Technical double routing
        intents_1 = agents.classify_intent("I paid yesterday but Premium is still locked")
        self.assertIn("billing", intents_1)
        self.assertIn("technical", intents_1)

        # 2. FAQ routing
        intents_2 = agents.classify_intent("What are your store hours in New York?")
        self.assertIn("faq", intents_2)

        # 3. Complaint routing
        intents_3 = agents.classify_intent("This service is terrible and my device is broken")
        self.assertIn("complaint", intents_3)
        self.assertIn("technical", intents_3)

    def test_rag_retrieval(self):
        """Verifies RAG system matches queries with correct files."""
        context = agents.retrieve_context("Can I get a refund?", top_k=1)
        self.assertTrue(len(context) > 0)
        self.assertEqual(context[0]["source"], "refund_policy.txt")

    def test_complaint_escalation(self):
        """Verifies complaint agent triggers escalated: true."""
        out = agents.route_and_aggregate("This customer service is terrible")
        self.assertTrue(out["meta"]["escalated"])
        self.assertIn("complaint", out["meta"]["agents_involved"])

    def test_database_logging_and_history(self):
        """Verifies session memory logging and historical query retrievals."""
        session_id = "test_verification_session_99"
        
        # Clear existing logs for this session if any
        conn = sqlite3.connect(db.DB_PATH)
        c = conn.cursor()
        c.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
        conn.commit()
        conn.close()

        # Send request
        response = self.client.post("/chat", json={
            "session_id": session_id,
            "message": "I paid yesterday but Premium is still locked"
        })
        self.assertEqual(response.status_code, 200)
        data = response.json()
        
        # Verify agents
        self.assertIn("billing", data["agents_involved"])
        self.assertIn("technical", data["agents_involved"])

        # Fetch history
        hist_response = self.client.get(f"/history/{session_id}")
        self.assertEqual(hist_response.status_code, 200)
        hist_data = hist_response.json()
        self.assertEqual(len(hist_data["history"]), 2) # User + Assistant
        
        # Verify message text format
        self.assertEqual(hist_data["history"][0]["sender"], "user")
        self.assertEqual(hist_data["history"][1]["sender"], "assistant")
        self.assertIsNotNone(hist_data["history"][1]["meta"])

if __name__ == "__main__":
    unittest.main()
