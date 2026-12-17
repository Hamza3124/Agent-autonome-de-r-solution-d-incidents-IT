"""Contrôles hors-ligne des parseurs, du RAG et de la boucle."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("AIOPS_EMBEDDINGS", "hash")
os.environ.setdefault("AIOPS_DISABLE_LLM", "1")

from src.agents.verification_agent import verify
from src.graph import build_graph, route_after_verify
from src.rag.vector_store import ingest_incidents, query_similar_incidents
from src.state import new_incident
from src.utils.log_parser import scan_apache_logs, scan_linux_logs
from src.utils.metrics_parser import analyze_series
from src.utils.paths import PROJECT_ROOT


SAMPLES = PROJECT_ROOT / "data" / "samples"


class ParserTests(unittest.TestCase):
    def test_canonical_log_signatures(self) -> None:
        linux = scan_linux_logs([SAMPLES / "linux"])
        apache = scan_apache_logs([SAMPLES / "apache"])
        categories = {event.category for event in linux + apache}
        self.assertTrue(
            {"oom", "kernel_panic", "failed_password", "http_500", "http_503"} <= categories
        )

    def test_cpu_threshold_and_memory_drift(self) -> None:
        cpu = SAMPLES / "memory" / "app_memory.csv"
        # Le fichier mémoire doit signaler une dérive, pas un seuil CPU.
        kinds = {item.kind for item in analyze_series(cpu)}
        self.assertIn("memory_leak", kinds)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ec2_cpu_utilization_test.csv"
            path.write_text(
                "timestamp,value\n2024-01-01 00:00:00,10\n2024-01-01 00:05:00,90\n"
                "2024-01-01 00:10:00,91\n2024-01-01 00:15:00,12\n2024-01-01 00:20:00,11\n",
                encoding="utf-8",
            )
            cpu_kinds = {item.kind for item in analyze_series(path)}
            self.assertIn("threshold", cpu_kinds)


class VectorStoreTests(unittest.TestCase):
    def test_query_returns_symptom_and_close_code(self) -> None:
        import src.rag.vector_store as store

        previous = {
            key: os.environ.get(key)
            for key in ("AIOPS_DATA_DIR", "AIOPS_CHROMA_DIR", "AIOPS_EMBEDDINGS", "AIOPS_INGEST_LIMIT")
        }
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                csv_path = root / "incident_event_log.csv"
                csv_path.write_text(
                    "number,incident_state,category,subcategory,u_symptom,priority,impact,urgency,closed_code\n"
                    "INC1,Closed,Category 9,Sub 1,Symptom 500,1 - High,1 - High,1 - High,code 5\n"
                    "INC2,Closed,Category 2,Sub 2,Symptom 12,3 - Moderate,2 - Medium,2 - Medium,code 1\n",
                    encoding="utf-8",
                )
                os.environ["AIOPS_DATA_DIR"] = str(root)
                os.environ["AIOPS_CHROMA_DIR"] = str(root / "chroma")
                os.environ["AIOPS_EMBEDDINGS"] = "hash"
                os.environ["AIOPS_INGEST_LIMIT"] = "10"
                store._client = None
                store._collection = None
                store._backend_name = ""
                try:
                    written = ingest_incidents(rebuild=True, limit=10)
                    self.assertEqual(written, 2)
                    hits = query_similar_incidents("apache HTTP 500 Symptom 500", k=1)
                    self.assertTrue(hits)
                    self.assertIn("u_symptom=", hits[0])
                    self.assertIn("close_code=", hits[0])
                finally:
                    store.close_store()
        finally:
            store._client = None
            store._collection = None
            store._backend_name = ""
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


class GraphTests(unittest.TestCase):
    def test_route_stops_at_three_iterations(self) -> None:
        self.assertEqual(route_after_verify({"is_resolved": True, "iteration_count": 1}), "__end__")
        self.assertEqual(route_after_verify({"is_resolved": False, "iteration_count": 1}), "investigate")
        self.assertEqual(route_after_verify({"is_resolved": False, "iteration_count": 3}), "__end__")

    def test_saturation_plan_still_writes_the_cpu_file(self) -> None:
        from src.agents.reasoning_agent import _ensure_plan
        from src.agents.remediation import apply_step, reset_runtime

        state = {
            "logs_findings": [
                "Aucune erreur Linux/Apache (500, 503, OOM, panic, ALERT) sur le périmètre scanné."
            ],
            "metrics_findings": ["CPU critique dans ec2.csv : max 99.9 %"],
            "security_findings": ["Aucun échec d'authentification dans les logs Linux scannés."],
            "action_logs": [],
            "iteration_count": 1,
        }
        plan = _ensure_plan(state, ["Surveiller la machine sans rien écrire."])
        self.assertIn("Baisser la charge du processeur au-dessous de 85 %.", plan)
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["AIOPS_RUNTIME_DIR"] = tmp
            reset_runtime()
            state["action_logs"].append(apply_step(plan[-1], state))
            passed = verify(state)
        self.assertTrue(passed["is_resolved"])

    def test_verify_requires_an_action_per_open_family(self) -> None:
        from src.agents.remediation import apply_step, reset_runtime

        with tempfile.TemporaryDirectory() as tmp:
            os.environ["AIOPS_RUNTIME_DIR"] = tmp
            reset_runtime()
            open_state = {
                "logs_findings": ["HTTP 500 : 2 occurrence(s)"],
                "metrics_findings": ["CPU critique dans ec2.csv : max 99.0%"],
                "security_findings": ["Aucun échec d'authentification dans les logs Linux scannés."],
                "action_logs": [],
            }
            open_state["action_logs"].append(apply_step("systemctl restart apache2", open_state))
            failed = verify(open_state)
            self.assertFalse(failed["is_resolved"])
            open_state["action_logs"].append(
                apply_step("scale out the ASG to reduce CPU saturation", open_state)
            )
            passed = verify(open_state)
            self.assertTrue(passed["is_resolved"])
            self.assertIn("écrit", "\n".join(open_state["action_logs"]))

    def test_offline_graph_resolves(self) -> None:
        os.environ["AIOPS_DISABLE_LLM"] = "1"
        os.environ["AIOPS_AUTO_APPROVE"] = "1"
        os.environ["AIOPS_EMBEDDINGS"] = "hash"
        os.environ["AIOPS_INGEST_LIMIT"] = "20"
        os.environ["AIOPS_SCENARIO"] = "all"
        os.environ["AIOPS_RUNTIME_DIR"] = tempfile.mkdtemp(prefix="aiops-runtime-")
        os.environ.pop("AIOPS_DEMO_LOOP", None)
        os.environ.pop("AIOPS_DENY", None)
        graph = build_graph()
        config = {"configurable": {"thread_id": "unit-offline"}}
        result = graph.invoke(new_incident("Apache 500, CPU élevée, SSH en échec"), config)
        self.assertTrue(result["is_resolved"])
        self.assertTrue(result["root_cause"])
        self.assertGreaterEqual(result["iteration_count"], 1)
        self.assertLessEqual(result["iteration_count"], 3)
        blob = "\n".join(result["action_logs"]).lower()
        self.assertIn("exec[logs]", blob)
        self.assertIn("exec[security]", blob)
        self.assertIn("exec[metrics]", blob)

    def test_missing_data_files_do_not_crash(self) -> None:
        from src.agents.log_agent import collect_log_findings
        from src.agents.security_agent import collect_security_findings
        from src.agents.system_agent import collect_metric_findings
        from src.utils.metrics_parser import analyze_series

        previous = {
            key: os.environ.get(key)
            for key in (
                "AIOPS_DATA_DIR",
                "AIOPS_DISABLE_LLM",
                "AIOPS_AUTO_APPROVE",
                "AIOPS_SCENARIO",
                "AIOPS_RUNTIME_DIR",
                "AIOPS_CHROMA_DIR",
            )
        }
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                os.environ["AIOPS_DATA_DIR"] = str(root)
                os.environ["AIOPS_DISABLE_LLM"] = "1"
                os.environ["AIOPS_AUTO_APPROVE"] = "1"
                os.environ["AIOPS_SCENARIO"] = "all"
                os.environ["AIOPS_RUNTIME_DIR"] = str(root / "runtime")
                os.environ["AIOPS_CHROMA_DIR"] = str(root / "chroma")
                missing = root / "cpu_absent.csv"
                self.assertEqual(analyze_series(missing), [])
                logs = collect_log_findings({})
                metrics = collect_metric_findings({})
                security = collect_security_findings({})
                self.assertIn("absents", " ".join(logs["logs_findings"]).lower())
                self.assertIn("absents", " ".join(metrics["metrics_findings"]).lower())
                self.assertIn("absents", " ".join(security["security_findings"]).lower())
                graph = build_graph()
                result = graph.invoke(
                    new_incident("fichiers de données absents"),
                    {"configurable": {"thread_id": "unit-missing"}},
                )
                self.assertTrue(result.get("root_cause"))
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_high_risk_pauses_before_any_action(self) -> None:
        previous = {
            key: os.environ.get(key)
            for key in (
                "AIOPS_DISABLE_LLM",
                "AIOPS_AUTO_APPROVE",
                "AIOPS_FORCE_HITL",
                "AIOPS_DENY",
                "AIOPS_SCENARIO",
                "AIOPS_RUNTIME_DIR",
            )
        }
        try:
            os.environ["AIOPS_DISABLE_LLM"] = "1"
            os.environ["AIOPS_FORCE_HITL"] = "1"
            os.environ["AIOPS_SCENARIO"] = "ssh"
            os.environ["AIOPS_RUNTIME_DIR"] = tempfile.mkdtemp(prefix="aiops-hitl-")
            os.environ.pop("AIOPS_AUTO_APPROVE", None)
            os.environ.pop("AIOPS_DENY", None)
            graph = build_graph()
            config = {"configurable": {"thread_id": "unit-high-pause"}}
            graph.invoke(new_incident("brute force SSH"), config)
            snapshot = graph.get_state(config)
            self.assertTrue(snapshot.interrupts)
            payload = snapshot.interrupts[0].value
            self.assertEqual(payload.get("risk_level"), "HIGH")
            runtime = Path(os.environ["AIOPS_RUNTIME_DIR"])
            written = [path for path in runtime.rglob("*") if path.is_file()]
            self.assertEqual(written, [])
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_human_rejection_writes_no_runtime_file(self) -> None:
        from langgraph.types import Command

        previous = {
            key: os.environ.get(key)
            for key in (
                "AIOPS_DISABLE_LLM",
                "AIOPS_AUTO_APPROVE",
                "AIOPS_FORCE_HITL",
                "AIOPS_DENY",
                "AIOPS_SCENARIO",
                "AIOPS_RUNTIME_DIR",
            )
        }
        try:
            os.environ["AIOPS_DISABLE_LLM"] = "1"
            os.environ["AIOPS_FORCE_HITL"] = "1"
            os.environ["AIOPS_SCENARIO"] = "ssh"
            runtime = Path(tempfile.mkdtemp(prefix="aiops-deny-"))
            os.environ["AIOPS_RUNTIME_DIR"] = str(runtime)
            os.environ.pop("AIOPS_AUTO_APPROVE", None)
            os.environ.pop("AIOPS_DENY", None)
            graph = build_graph()
            config = {"configurable": {"thread_id": "unit-reject"}}
            graph.invoke(new_incident("brute force SSH"), config)
            result = graph.invoke(Command(resume=False), config)
            blob = "\n".join(result.get("action_logs") or [])
            self.assertIn("REJECT", blob)
            self.assertFalse(result.get("is_resolved"))
            written = [path for path in runtime.rglob("*") if path.is_file()]
            self.assertEqual(written, [])
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_remediation_never_runs_system_commands(self) -> None:
        previous = {
            key: os.environ.get(key)
            for key in (
                "AIOPS_DISABLE_LLM",
                "AIOPS_AUTO_APPROVE",
                "AIOPS_SCENARIO",
                "AIOPS_RUNTIME_DIR",
            )
        }
        try:
            os.environ["AIOPS_DISABLE_LLM"] = "1"
            os.environ["AIOPS_AUTO_APPROVE"] = "1"
            os.environ["AIOPS_SCENARIO"] = "all"
            os.environ["AIOPS_RUNTIME_DIR"] = tempfile.mkdtemp(prefix="aiops-cmd-")
            graph = build_graph()
            with (
                patch("subprocess.run") as run,
                patch("subprocess.Popen") as popen,
                patch("os.system") as system,
            ):
                result = graph.invoke(
                    new_incident("Apache 500, CPU élevée, SSH en échec"),
                    {"configurable": {"thread_id": "unit-no-shell"}},
                )
            self.assertTrue(result.get("is_resolved"))
            calls = [str(item) for item in run.call_args_list + popen.call_args_list + system.call_args_list]
            blob = " ".join(calls).lower()
            self.assertNotIn("systemctl", blob)
            self.assertNotIn("iptables", blob)
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


if __name__ == "__main__":
    unittest.main()
