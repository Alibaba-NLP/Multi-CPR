import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from rerank.evaluate import evaluation as Rerank
from retrieval.evaluate import evaluation as Retrieval


class QueryCoverageTest(unittest.TestCase):
    def test_missing_queries_contribute_zero_and_unjudged_queries_are_ignored(self):
        with TemporaryDirectory() as folder:
            gold = Path(folder) / "qrels"
            run = Path(folder) / "results"
            gold.write_text("q1\t0\tp1\t1\nq2\t0\tp2\t1\n")
            for evaluator, row in ((Retrieval, "{}\tp1\t1\n"), (Rerank, "{} Q0 p1 1 1 run\n")):
                for queries, expected in ((["q1", "unknown"], 0.5), (["unknown"], 0.0), ([], 0.0)):
                    with self.subTest(evaluator=evaluator.__module__, queries=queries):
                        run.write_text("".join(row.format(q) for q in queries))
                        self.assertEqual(evaluator(gold, run).eval(1), (expected, expected))
