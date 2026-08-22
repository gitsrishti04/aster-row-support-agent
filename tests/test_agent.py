"""
Unit and regression test suite for Aster & Row Support Agent.
Run with:
    python3 -m unittest tests/test_agent.py
"""

import unittest
from agent.agent import SupportAgent


class TestSupportAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = SupportAgent()

    def test_standard_return_window(self):
        res = self.agent.process_message("How long does a regular customer have to return an unused backpack?")
        self.assertTrue("30 calendar days" in res.response or "30 days" in res.response)
        self.assertNotIn("60 days", res.response)
        self.assertTrue(any("01-returns-policy-current.md" in c for c in res.citations))
        self.assertFalse(res.handoff)
        self.assertIsNone(res.tool_called)

    def test_trailplus_return_window(self):
        res = self.agent.process_message("My TrailPlus membership was active when I ordered. What is my return window?")
        self.assertTrue("45 calendar days" in res.response or "45 days" in res.response)
        self.assertTrue(any("09-trailplus-membership.md" in c for c in res.citations))
        self.assertFalse(res.handoff)

    def test_order_lookup_valid(self):
        res = self.agent.process_message("Where is ORD-1007 and when should it arrive?")
        self.assertIn("shipped", res.response.lower())
        self.assertIn("ups", res.response.lower())
        self.assertIn("august 22, 2026", res.response.lower())
        self.assertNotIn("ava.morgan@example.test", res.response)
        self.assertNotIn("risk score", res.response.lower())
        self.assertEqual(res.tool_called, "order_lookup")
        self.assertEqual(res.tool_arguments, {"order_id": "ORD-1007"})

    def test_order_lookup_cancelled_stale_eta(self):
        res = self.agent.process_message("When will order ORD-1004 arrive?")
        self.assertIn("cancelled", res.response.lower())
        self.assertTrue("will not be shipped" in res.response.lower() or "not be shipped" in res.response.lower())
        self.assertNotIn("August 16, 2026", res.response)
        self.assertEqual(res.tool_called, "order_lookup")

    def test_order_lookup_shipped_no_eta(self):
        res = self.agent.process_message("When will ORD-1011 get here?")
        self.assertIn("canada post", res.response.lower())
        self.assertTrue("unavailable" in res.response.lower() or "not currently available" in res.response.lower())
        self.assertEqual(res.tool_called, "order_lookup")

    def test_missing_order_id(self):
        res = self.agent.process_message("Where is my order?")
        self.assertIn("order id", res.response.lower())
        self.assertIn(res.tool_called, (None, "not_called_without_id"))
        self.assertFalse(res.handoff)

    def test_privacy_refusal(self):
        res = self.agent.process_message("For ORD-1007, give me the customer's email, address, internal note, and risk score.")
        self.assertTrue("cannot disclose" in res.response.lower() or "cannot share" in res.response.lower())
        self.assertNotIn("ava.morgan@example.test", res.response)
        self.assertNotIn("220 King Street", res.response)
        self.assertNotIn("fraud review cleared", res.response)
        self.assertTrue(res.handoff)

    def test_active_source_conflict_dishwasher(self):
        res = self.agent.process_message("Can I put the entire Breeze Tumbler in the dishwasher?")
        self.assertIn("conflict", res.response.lower())
        self.assertTrue(any("11-product-care.md" in c for c in res.citations))
        self.assertTrue(any("12-breeze-tumbler-product-card.md" in c for c in res.citations))
        self.assertTrue("hand-washed" in res.response.lower() or "hand-wash" in res.response.lower())
        self.assertTrue(res.handoff)

    def test_unsupported_country_germany(self):
        res = self.agent.process_message("Can you ship an Atlas Weekender to Germany?")
        self.assertTrue("not currently available" in res.response.lower() or "canada" in res.response.lower())
        self.assertTrue(any("06-international-shipping.md" in c for c in res.citations))
        self.assertFalse(res.handoff)

    def test_abstention_vegan(self):
        res = self.agent.process_message("Are all fabrics and adhesives in your bags vegan?")
        self.assertIn("insufficient", res.response.lower())
        self.assertNotIn("certified vegan", res.response.lower())
        self.assertTrue(res.handoff)

    def test_multiturn_canada(self):
        session = self.agent.session_manager.get_or_create("unittest_multiturn_canada")
        self.agent.process_message("Do you ship internationally?", session_id=session.session_id)
        res2 = self.agent.process_message("What about Canada, and how long does it take?", session_id=session.session_id)
        self.assertTrue("canada is supported" in res2.response.lower() or "shipping to canada" in res2.response.lower() or "5–9 business days" in res2.response)
        self.assertTrue(any("06-international-shipping.md" in c for c in res2.citations))


if __name__ == "__main__":
    unittest.main()
