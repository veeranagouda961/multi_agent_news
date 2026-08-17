import os
import sys

# Ensure UTF-8 stdout encoding on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from pydantic import ValidationError


from models import ResearchResult, SummaryResult, NewsArticle
from agents.research_agent import ResearchAgent
from agents.summarizer_agent import SummarizerAgent
from agents.reporter_agent import ReporterAgent
from pipeline import NewsPipeline, PipelineExecutionResult


def test_models_validation():
    """Test Pydantic model validation rules."""
    print("\n--- [TEST 1] Testing Pydantic Model Validation ---")
    
    # Positive case: ResearchResult
    r = ResearchResult(
        topic="James Webb Telescope Discoveries",
        key_facts=["Discovered ancient galaxies from 13.4 billion years ago.", "Detected carbon dioxide on exoplanet WASP-39b."],
        sources=["NASA", "ESA", "Nature Journal"],
        raw_findings="Extensive infrared data confirming early universe star formation."
    )
    assert r.topic == "James Webb Telescope Discoveries"
    assert len(r.key_facts) == 2
    assert len(r.sources) == 3
    print("  [PASS] ResearchResult valid schema passed.")

    # Negative case: empty topic or empty key_facts
    try:
        ResearchResult(topic="", key_facts=[], raw_findings="findings")
        assert False, "Should have failed on empty topic and empty key_facts"
    except ValidationError:
        print("  [PASS] ResearchResult rejected empty topic / key_facts.")

    # Positive case: SummaryResult
    s = SummaryResult(
        topic="James Webb Telescope Discoveries",
        headline="JWST Unveils Earliest Known Cosmic Structures",
        summary="Recent observations by the James Webb Space Telescope have revealed...",
        key_points=["Early galaxies detected.", "Exoplanet atmospheres analyzed."],
        important_facts=["Cosmic timeline pushed back to 300 million years post Big Bang."]
    )
    assert s.headline.startswith("JWST")
    print("  [PASS] SummaryResult valid schema passed.")

    # Negative case: SummaryResult with empty summary
    try:
        SummaryResult(
            topic="Topic",
            headline="Headline",
            summary="",
            key_points=["Point 1"],
            important_facts=["Fact 1"]
        )
        assert False, "Should have failed on empty summary"
    except ValidationError:
        print("  [PASS] SummaryResult rejected empty summary.")

    # Positive case: NewsArticle
    a = NewsArticle(
        headline="Astronomers Stunned by Webb Telescope's Deep Space Revelations",
        introduction="CAPE CANAVERAL — NASA's James Webb Space Telescope continues to rewrite astronomy textbooks...",
        body="In a series of peer-reviewed papers published this week, international researchers detailed...",
        conclusion="As more data streams from the telescope, scientists anticipate further revisions to cosmology.",
        sources=["NASA Press Release", "Space Telescope Science Institute"]
    )
    assert a.headline != ""
    assert len(a.sources) == 2
    print("  [PASS] NewsArticle valid schema passed.")


def test_agent_input_isolation():
    """Verify that agents reject invalid input types at the interface level."""
    print("\n--- [TEST 2] Testing Agent Type & Interface Isolation ---")
    
    research_agent = ResearchAgent()
    summarizer_agent = SummarizerAgent()
    reporter_agent = ReporterAgent()

    # Research agent should reject empty topic
    try:
        research_agent.run("")
        assert False, "ResearchAgent should reject empty topic."
    except ValueError:
        print("  [PASS] ResearchAgent rejected empty topic.")

    # Summarizer agent must reject raw strings or invalid objects
    try:
        summarizer_agent.run("just a string, not ResearchResult")  # type: ignore
        assert False, "SummarizerAgent should reject non-ResearchResult input."
    except TypeError:
        print("  [PASS] SummarizerAgent rejected non-ResearchResult input.")

    # Reporter agent must reject raw strings or invalid objects
    try:
        reporter_agent.run({"not": "SummaryResult"})  # type: ignore
        assert False, "ReporterAgent should reject non-SummaryResult input."
    except TypeError:
        print("  [PASS] ReporterAgent rejected non-SummaryResult input.")


def test_pipeline_malformed_intermediate_rejection():
    """Verify pipeline rejects malformed intermediate mock agents."""
    print("\n--- [TEST 3] Testing Pipeline Malformed Intermediate Detection ---")
    
    # Mock an agent that returns invalid/malformed data
    class BadResearchAgent:
        def run(self, topic: str):
            # Returns an invalid dictionary missing required fields
            return {"topic": topic, "key_facts": []}  # empty key_facts violates min_length=1

    bad_pipeline = NewsPipeline(research_agent=BadResearchAgent())  # type: ignore
    try:
        bad_pipeline.run("Test Topic")
        assert False, "Pipeline should fail when ResearchAgent returns malformed output."
    except RuntimeError as e:
        print(f"  [PASS] Pipeline caught and rejected malformed Stage 1 output: {e}")


def test_live_end_to_end_pipeline():
    """Run live multi-agent pipeline with Azure OpenAI."""
    print("\n--- [TEST 4] Testing Live End-to-End Multi-Agent Pipeline ---")
    
    topic = "Breakthroughs in Quantum Computing in 2026"
    pipeline = NewsPipeline()

    stages_executed = []

    def on_start(stage: str):
        stages_executed.append(f"start:{stage}")
        print(f"  -> Executing: {stage}", flush=True)

    def on_complete(stage: str, result: object):
        stages_executed.append(f"complete:{stage}")
        print(f"  -> Completed & Validated: {stage}", flush=True)

    res: PipelineExecutionResult = pipeline.run(
        topic=topic,
        on_stage_start=on_start,
        on_stage_complete=on_complete
    )

    # Verify all stages executed in correct order
    expected_sequence = [
        "start:Research Agent",
        "complete:Research Agent",
        "start:Summarizer Agent",
        "complete:Summarizer Agent",
        "start:Reporter Agent",
        "complete:Reporter Agent"
    ]
    assert stages_executed == expected_sequence, f"Unexpected stage sequence: {stages_executed}"

    # Verify structured artifacts
    assert isinstance(res.research_result, ResearchResult)
    assert len(res.research_result.key_facts) >= 1
    assert res.research_result.raw_findings != ""

    assert isinstance(res.summary_result, SummaryResult)
    assert res.summary_result.headline != ""
    assert len(res.summary_result.key_points) >= 1
    assert len(res.summary_result.important_facts) >= 1

    assert isinstance(res.article, NewsArticle)
    assert res.article.headline != ""
    assert res.article.introduction != ""
    assert res.article.body != ""
    assert res.article.conclusion != ""

    print("  [PASS] Live pipeline successfully generated and validated all 3 stages:")
    print(f"    - Research Facts Count: {len(res.research_result.key_facts)}")
    print(f"    - Summary Headline: {res.summary_result.headline}")
    print(f"    - Article Headline: {res.article.headline}")
    print(f"    - Article Sources Count: {len(res.article.sources)}")


if __name__ == "__main__":
    print("=" * 60)
    print("RUNNING MULTI-AGENT NEWS PIPELINE TEST SUITE")
    print("=" * 60)
    
    test_models_validation()
    test_agent_input_isolation()
    test_pipeline_malformed_intermediate_rejection()
    test_live_end_to_end_pipeline()
    
    print("\n" + "=" * 60)
    print("ALL TESTS PASSED SUCCESSFULLY!")
    print("=" * 60)
