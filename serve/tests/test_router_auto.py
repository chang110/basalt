"""The reserved name `auto`: it reaches the model a request would otherwise turn to, and /v1/models lists it."""
from __future__ import annotations

import unittest

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.router import Router
from serve.service import Service
from serve.tests.test_router import Base, TEMPLATE
from serve.util.text import ByteTokenizer


class Routing(Base):
    def test_auto_goes_to_the_loaded_model_with_no_swap(self):
        self.assertEqual(self.chat("A")[0], 200)
        del self.events[:]
        for _ in range(3):
            status, body = self.chat("auto")
            self.assertEqual(status, 200, body)
            self.assertIn("answer of A", body)
        self.assertEqual(self.order(), [])                    # the loaded model answers; nothing starts or ends
        self.assertEqual(self.router.swaps, 1)

    def test_auto_follows_the_loaded_model_after_a_swap(self):
        self.assertEqual(self.chat("A")[0], 200)
        self.assertEqual(self.chat("B")[0], 200)
        del self.events[:]
        status, body = self.chat("auto")
        self.assertEqual(status, 200, body)
        self.assertIn("answer of B", body)
        self.assertEqual(self.order(), [])

    def test_auto_loads_the_first_model_when_none_is_loaded(self):
        status, body = self.chat("auto")
        self.assertEqual(status, 200, body)
        self.assertIn("answer of A", body)
        self.assertEqual(self.order(), [("start", "A")])

    def test_auto_reaches_a_model_loaded_outside_the_queue(self):
        # the page's Load button loads a model without a turn; auto must reach it, not the first configured
        self.engines["B"].restart()
        self.router.mark_loaded(self.svcs["B"])
        del self.events[:]
        status, body = self.chat("auto")
        self.assertEqual(status, 200, body)
        self.assertIn("answer of B", body)
        self.assertEqual(self.order(), [])                    # B answers; nothing swaps

    def test_auto_is_listed_with_the_facts_of_the_model_it_reaches(self):
        data = {m["id"]: m for m in self.get("/v1/models")[1]["data"]}
        self.assertEqual(set(data), {"A", "B", "auto"})
        self.assertIn("reasoning", data["auto"])


class Turns(Base):
    def run_with_a_running_request(self):
        """A is loaded with one reply held back; returns its results dict and thread."""
        self.assertEqual(self.chat("A")[0], 200)
        del self.events[:]
        self.engines["A"].release.clear()
        out = {}
        t = self.chat_later("A", out, "first")
        self.wait_until(lambda: self.engines["A"].generating == 1)
        return out, t

    def test_auto_joins_the_batch_of_the_model_the_queue_turns_to(self):
        out, t = self.run_with_a_running_request()
        later = {}
        tb = self.chat_later("B", later, "b1")
        self.wait_until(lambda: self.queued() == ["B"])
        ta = self.chat_later("auto", later, "auto")
        self.wait_until(lambda: self.queued() == ["B", "B"])   # auto resolved to B, the head of the queue
        self.engines["A"].release.set()
        t.join(10)
        tb.join(10)
        ta.join(10)
        self.assertEqual(out["first"][0], 200)
        self.assertEqual(later["b1"][0], 200)
        self.assertEqual(later["auto"][0], 200)
        self.assertIn("answer of B", later["auto"][1])
        self.assertEqual(self.order(), [("end", "A"), ("start", "B")])   # one swap carries both B requests


class AutoListing(unittest.TestCase):
    def test_the_auto_row_mirrors_the_model_a_request_reaches(self):
        tok = ByteTokenizer()
        template = ChatTemplate.from_file(TEMPLATE)
        head = Service(MockEngine(tok, "Hello.", max_context=4096), tok, template, model_name="H")
        tail = Service(MockEngine(tok, "Hello.", max_context=8192), tok, template, model_name="T")
        router = Router([head, tail])
        rows = {row["id"]: row for row in router.listing()}
        self.assertEqual(sorted(rows), ["H", "T", "auto"])
        self.assertEqual(rows["auto"]["context_length"], 4096)      # auto goes to the head, the first configured model
        self.assertEqual(rows["auto"]["reasoning"], rows["H"]["reasoning"])


if __name__ == "__main__":
    unittest.main()
