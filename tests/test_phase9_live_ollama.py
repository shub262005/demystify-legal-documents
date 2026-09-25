"""
Phase 9: Live Ollama Integration Test Suite
Requires active Ollama server at http://localhost:11434 with qwen3:4b.
Skips cleanly if Ollama is not running.
"""

import os
import sys
import unittest
import urllib.request
import json
import time

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.services.local_llm import LocalLLMService
from app.agents.supervisor import supervisor_node
from app.agents.explanation_agent import explanation_agent_node


def _is_ollama_online(base_url="http://localhost:11434", model="qwen3:4b") -> bool:
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/api/tags")
        with urllib.request.urlopen(req, timeout=2) as resp:
            if resp.status != 200:
                return False
            data = json.loads(resp.read().decode("utf-8"))
            models = [m.get("name", "") for m in data.get("models", [])]
            return any(model in m or m.startswith(model) for m in models)
    except Exception:
        return False


class TestPhase9LiveOllama(unittest.TestCase):
    """Live Ollama and Qwen3 4B tests on actual laptop GPU."""

    @classmethod
    def setUpClass(cls):
        # Force live Ollama mode (override any mock flags)
        os.environ["MOCK_LOCAL_LLM"] = "false"
        os.environ["ENABLE_LOCAL_LLM"] = "true"
        cls.service = LocalLLMService()

        if not _is_ollama_online(cls.service.base_url, cls.service.model):
            raise unittest.SkipTest(
                f"Ollama server is not reachable at {cls.service.base_url} or model '{cls.service.model}' is missing."
            )

    def test_1_ollama_service_availability(self):
        """Test 1: Verify Ollama server and Qwen3 4B model availability."""
        status = self.service.check_availability()
        self.assertTrue(status.get("available"), f"Ollama model check failed: {status}")
        self.assertEqual(status.get("provider"), "ollama")
        self.assertEqual(status.get("model"), "qwen3:4b")
        print(f"\n[PASSED] Live Test 1: Ollama available with model {status.get('model')}")

    def test_2_live_generation_and_latency(self):
        """Test 2: Small live generation query and latency measurement."""
        llm = self.service.get_llm()
        t0 = time.time()
        res = llm.invoke("Explain what a legal notice period means in one sentence.")
        latency = round(time.time() - t0, 2)

        content = self.service.clean_llm_response(res.content)
        self.assertGreater(len(content), 10, "Response content must not be empty")
        self.assertNotIn("<think>", content, "Response must not contain <think> tags")
        print(f"[PASSED] Live Test 2: Qwen3 4B answered in {latency}s: '{content[:80]}...'")

    def test_3_thinking_output_suppression(self):
        """Test 3: Verify reasoning/thinking mode is suppressed and stripped."""
        llm = self.service.get_llm()
        # Prompt that typically triggers reasoning
        res = llm.invoke("Compare a lease and an agreement to lease in two concise bullets.")
        content = self.service.clean_llm_response(res.content)
        self.assertNotIn("<think>", content)
        self.assertNotIn("</think>", content)
        self.assertTrue(len(content.strip()) > 0)
        print("[PASSED] Live Test 3: Thinking tags verified suppressed from output")

    def test_4_supervisor_live_routing(self):
        """Test 4: Supervisor routing with live Qwen3 4B model."""
        state = {"user_query": "What is the termination notice period under this agreement?"}
        res = supervisor_node(state)
        self.assertEqual(res.get("route"), "CLAUSE")

        state2 = {"user_query": "What are the tenant liabilities and penalties for default?"}
        res2 = supervisor_node(state2)
        self.assertEqual(res2.get("route"), "RISK")
        print(f"[PASSED] Live Test 4: Supervisor routed CLAUSE -> {res.get('route')}, RISK -> {res2.get('route')}")

    def test_5_explanation_agent_grounding(self):
        """Test 5: Explanation Agent live synthesis with source preservation."""
        state = {
            "user_query": "What is the notice period for lease cancellation?",
            "document_id": "test_doc_live",
            "route": "CLAUSE",
            "specialist_result": "The document specifies that either party must provide thirty (30) days written notice.",
            "retrieved_chunks": [
                {
                    "text": "Either party may terminate the lease upon thirty (30) days prior written notice.",
                    "metadata": {"page": 3, "filename": "lease.pdf"},
                }
            ],
            "knowledge_chunks": [],
        }
        res = explanation_agent_node(state)
        ans = res.get("final_answer", "")
        self.assertIn("30", ans, "Explanation must preserve exact notice period '30'")
        self.assertNotIn("<think>", ans)
        print(f"[PASSED] Live Test 5: Grounded explanation synthesized: '{ans[:100]}...'")


if __name__ == "__main__":
    unittest.main(verbosity=2)
