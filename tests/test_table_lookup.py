"""Small local checks for choosing repeated table numbers safely."""

import unittest

from rag.generate import (
    _correct_known_xg_wording,
    _answer_length_guidance,
    _has_usable_evidence,
    _normalize_answer_citations,
    _select_table_candidate,
    _table_content,
    _trim_source_recommendation,
)


class TableLookupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.candidates = [
            {
                "parts": [{
                    "title": "A Bayesian approach for determining player abilities in football",
                    "document": "bayesian-paper",
                    "text": (
                        "Table 5: Player rankings by observed goals\n"
                        "| Rank | Player | Observed goals | Model rank |\n"
                        "|---|---|---:|---:|\n"
                        "| 1 | Suarez | 31 | 402 |\n"
                        "Figure 1: Nearby figure text should not be part of the table."
                    ),
                }],
            },
            {
                "parts": [{
                    "title": "A passing-network comparison",
                    "document": "passing-paper",
                    "text": (
                        "Table 5: Network models\n"
                        "| Model | Accuracy | Precision |\n"
                        "|---|---:|---:|\n"
                        "| GNN | 0.84 | 0.81 |"
                    ),
                }],
            },
        ]

    def test_observed_goal_question_selects_goal_scorers_table(self) -> None:
        question = (
            "In Table 5 that ranks football players by observed goals, "
            "who is ranked first, and how many observed goals did they score?"
        )
        selected = _select_table_candidate(question, self.candidates)
        self.assertIsNotNone(selected)
        self.assertIn("Bayesian approach", selected["parts"][0]["title"])
        text = _table_content(selected, "5")
        self.assertIn("suarez", text)
        self.assertIn("31", text)

    def test_generic_table_question_asks_for_more_detail(self) -> None:
        self.assertIsNone(_select_table_candidate("What does Table 5 show?", self.candidates))

    def test_table_excerpt_does_not_include_nearby_figure_text(self) -> None:
        selected = _select_table_candidate(
            "In Table 5 that ranks football players by observed goals, who is ranked first?",
            self.candidates,
        )
        self.assertIsNotNone(selected)
        text = _table_content(selected, "5")
        self.assertIn("suarez", text)
        self.assertNotIn("figure", text)

    def test_source_label_becomes_a_verified_passage_citation(self) -> None:
        evidence = [{"chunk_id": "abc123456789", "text": "Evidence"}]
        text, warning, cited = _normalize_answer_citations(
            "Pitch control uses zones [S1]. The paper cites prior work [7, 23].", evidence
        )
        self.assertFalse(warning)
        self.assertEqual(cited, {"abc123456789"})
        self.assertIn("[abc123456789]", text)
        self.assertTrue(text.endswith("."))
        self.assertNotIn("[7, 23]", text)

    def test_missing_model_citation_adds_a_visible_source_and_warning(self) -> None:
        evidence = [{"chunk_id": "abc123456789", "text": "Evidence"}]
        text, warning, cited = _normalize_answer_citations("Pitch control uses zones.", evidence)
        self.assertTrue(warning)
        self.assertFalse(cited)
        self.assertTrue(text.endswith("[abc123456789]"))

    def test_grouped_model_citations_become_separate_verified_sources(self) -> None:
        evidence = [
            {"chunk_id": "source-chunk-0001"},
            {"chunk_id": "source-chunk-0002"},
        ]
        text, warning, cited = _normalize_answer_citations("Both points apply [S1, S2].", evidence)
        self.assertFalse(warning)
        self.assertEqual(cited, {"source-chunk-0001", "source-chunk-0002"})
        self.assertIn("[source-chunk-0001] [source-chunk-0002]", text)

    def test_metadata_only_and_references_are_not_evidence(self) -> None:
        self.assertFalse(_has_usable_evidence({"section": "Unspecified", "text": "Paper: X\nSection: Unspecified\nArticle"}))
        self.assertFalse(_has_usable_evidence({"section": "References", "text": "A long list of references with enough words to pass the text length check."}))
        self.assertTrue(_has_usable_evidence({"section": "Introduction", "text": "Expected goals sums the shot-level scoring probabilities to estimate expected scoring volume for a team."}))

    def test_xg_wording_correction_uses_expected_value_and_sum(self) -> None:
        text = _correct_known_xg_wording(
            "Expected goals (xG) is a way to estimate how likely a team is to score based on their individual shots. "
            "The average scoring probability is used. A team should score 2 goals."
        )
        self.assertIn("expected number of goals", text)
        self.assertIn("sum of shot probabilities", text)
        self.assertIn("is expected to score", text)

    def test_source_recommendation_stays_focused(self) -> None:
        guidance = _answer_length_guidance("I need a citation. What should I retrieve?")
        self.assertIn("single best matching paper", guidance)
        answer = (
            "The best paper is Paper A [source-chunk-0001]. This paper explains the requested method.\n\n"
            "It also reports extra model results that were not requested [source-chunk-0002]."
        )
        self.assertEqual(
            _trim_source_recommendation("What should I retrieve?", answer),
            "The best paper is Paper A [source-chunk-0001]. This paper explains the requested method.",
        )


if __name__ == "__main__":
    unittest.main()
