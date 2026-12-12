import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
from groq import APIStatusError
from langchain.messages import AIMessage
from streamlit.testing.v1 import AppTest

with patch.dict(os.environ, {"GROQ_API_KEY": "test-key", "LANGSMITH_TRACING": "false"}):
    from multiAgents import supervisedAgent


APP_PATH = str(Path(__file__).with_name("supervisedUI.py"))


class SupervisedUITests(unittest.TestCase):
    def test_model_limits_completion_tokens(self):
        self.assertLessEqual(supervisedAgent.llm._default_params["max_tokens"], 2048)

    def test_truncated_research_is_not_treated_as_complete(self):
        response = AIMessage(
            content="Incomplete findings",
            response_metadata={"finish_reason": "length"},
        )
        with patch.object(supervisedAgent, "llm") as llm:
            llm.invoke.return_value = response
            with self.assertRaisesRegex(RuntimeError, "output token limit"):
                supervisedAgent.researcher_agent({"current_task": "Investigate AI"})

    def test_agent_prompts_request_concise_output_and_include_context(self):
        state = {
            "current_task": "Investigate AI",
            "research_data": "Research findings",
            "analysis_data": "Analysis findings",
        }
        cases = [
            (supervisedAgent.researcher_agent, "250 words", ["Investigate AI"]),
            (
                supervisedAgent.analyst_agent,
                "250 words",
                ["Investigate AI", "Research findings"],
            ),
            (
                supervisedAgent.writer_agent,
                "400 words",
                ["Investigate AI", "Research findings", "Analysis findings"],
            ),
        ]
        with patch.object(supervisedAgent, "llm") as llm:
            llm.invoke.return_value = AIMessage(content="Concise response")
            for agent, limit, context in cases:
                with self.subTest(agent=agent.__name__):
                    agent(state)
                    prompt = llm.invoke.call_args.args[0][0].content
                    self.assertIn(limit, prompt)
                    for text in context:
                        self.assertIn(text, prompt)

    def test_real_graph_updates_ui_and_report_survives_rerun(self):
        supervisor = Mock()
        supervisor.invoke.side_effect = [
            AIMessage(content="researcher"),
            AIMessage(content="analyst"),
            AIMessage(content="writer"),
        ]
        llm = Mock()
        llm.invoke.side_effect = [
            AIMessage(content="Research findings"),
            AIMessage(content="Analysis findings"),
            AIMessage(content="A final report"),
        ]
        with patch.dict(sys.modules, {"supervisedAgent": supervisedAgent}), patch.object(
            supervisedAgent, "create_supervisor_chain", return_value=supervisor
        ), patch.object(supervisedAgent, "llm", llm):
            app = AppTest.from_file(APP_PATH).run()
            app.text_area[0].set_value("Investigate AI")
            app.button[0].click().run()

            self.assertFalse(app.exception)
            run = app.session_state["supervised_run"]
            self.assertEqual(run["completed"], ["researcher", "analyst", "writer"])
            self.assertEqual(run["research_data"], "Research findings")
            self.assertEqual(run["analysis_data"], "Analysis findings")
            self.assertIn("A final report", run["final_report"])
            self.assertIn("Investigate AI", run["final_report"])
            self.assertEqual(run["status"], "Your report is ready.")
            self.assertEqual(len(app.get("download_button")), 1)

            app.run()
            self.assertIn("A final report", app.session_state["supervised_run"]["final_report"])
            self.assertEqual(llm.invoke.call_count, 3)

    def test_failure_is_visible_and_clears_previous_result(self):
        graph = Mock()
        graph.stream.side_effect = [
            iter([{"writer": {"final_report": "Previous report"}}]),
            RuntimeError("Service unavailable"),
        ]
        module = Mock(graph=graph)
        with patch.dict(sys.modules, {"supervisedAgent": module}):
            app = AppTest.from_file(APP_PATH).run()
            app.text_area[0].set_value("Investigate AI")
            app.button[0].click().run()
            self.assertEqual(app.session_state["supervised_run"]["final_report"], "Previous report")
            app.text_area[0].set_value("New topic")
            app.button[0].click().run()

        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["supervised_run"]["final_report"], "")
        self.assertIn("Service unavailable", app.error[0].value)

    def test_empty_task_does_not_start_workflow(self):
        graph = Mock()
        with patch.dict(sys.modules, {"supervisedAgent": Mock(graph=graph)}):
            app = AppTest.from_file(APP_PATH).run()
            app.button[0].click().run()

        graph.stream.assert_not_called()
        self.assertTrue(app.warning)

    def test_oversized_request_shows_actionable_error(self):
        request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        response = httpx.Response(413, request=request)
        error = APIStatusError(
            "Request too large",
            response=response,
            body={"error": {"code": "rate_limit_exceeded"}},
        )
        graph = Mock()
        graph.stream.side_effect = error
        with patch.dict(sys.modules, {"supervisedAgent": Mock(graph=graph)}):
            app = AppTest.from_file(APP_PATH).run()
            app.text_area[0].set_value("Investigate AI")
            app.button[0].click().run()

        self.assertFalse(app.exception)
        self.assertIn("Request too large", app.error[0].value)
        self.assertIn("shorter topic", app.error[0].value)
        self.assertIn("generated findings", app.error[0].value)


if __name__ == "__main__":
    unittest.main()
