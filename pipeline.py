"""
Pipeline orchestration for the Multi-Agent News Pipeline.
Sequentially coordinates ResearchAgent -> SummarizerAgent -> ReporterAgent
with strict Pydantic schema validation at each boundary.
"""

from typing import Optional, Callable
from pydantic import BaseModel, ValidationError

from models import ResearchResult, SummaryResult, NewsArticle
from agents.research_agent import ResearchAgent
from agents.summarizer_agent import SummarizerAgent
from agents.reporter_agent import ReporterAgent


class PipelineExecutionResult(BaseModel):
    """Container holding the complete execution trace and validated outputs of all stages."""
    topic: str
    research_result: ResearchResult
    summary_result: SummaryResult
    article: NewsArticle


class NewsPipeline:
    """
    Orchestrator for the sequential 3-agent news generation workflow:
    1. ResearchAgent -> ResearchResult
    2. Strict Validation: ResearchResult
    3. SummarizerAgent -> SummaryResult
    4. Strict Validation: SummaryResult
    5. ReporterAgent -> NewsArticle
    6. Strict Validation: NewsArticle
    """

    def __init__(
        self,
        research_agent: Optional[ResearchAgent] = None,
        summarizer_agent: Optional[SummarizerAgent] = None,
        reporter_agent: Optional[ReporterAgent] = None,
    ):
        self.research_agent = research_agent or ResearchAgent()
        self.summarizer_agent = summarizer_agent or SummarizerAgent()
        self.reporter_agent = reporter_agent or ReporterAgent()

    def run(
        self,
        topic: str,
        on_stage_start: Optional[Callable[[str], None]] = None,
        on_stage_complete: Optional[Callable[[str, object], None]] = None,
    ) -> PipelineExecutionResult:
        """
        Executes the end-to-end multi-agent pipeline for the given topic.

        Args:
            topic: The news topic to investigate and report.
            on_stage_start: Optional callback hook when a stage starts.
            on_stage_complete: Optional callback hook when a stage completes.

        Returns:
            PipelineExecutionResult containing all intermediate and final validated outputs.

        Raises:
            ValueError: If input topic is invalid.
            TypeError / ValidationError: If intermediate outputs fail schema validation.
            RuntimeError: If any agent or API call fails.
        """
        if not topic or not isinstance(topic, str) or not topic.strip():
            raise ValueError("NewsPipeline requires a non-empty news topic string.")

        clean_topic = topic.strip()

        # =====================================================================
        # STAGE 1: Research Agent
        # =====================================================================
        if on_stage_start:
            on_stage_start("Research Agent")

        raw_research = self.research_agent.run(clean_topic)

        # Explicit Stage 1 Validation
        try:
            if isinstance(raw_research, ResearchResult):
                research_result = raw_research
            elif isinstance(raw_research, dict):
                research_result = ResearchResult.model_validate(raw_research)
            else:
                raise TypeError(
                    f"Stage 1 Error: Expected ResearchResult, received {type(raw_research).__name__}"
                )
        except ValidationError as e:
            raise RuntimeError(
                f"Stage 1 Validation Failed: Research Agent output is malformed: {e}"
            ) from e

        if on_stage_complete:
            on_stage_complete("Research Agent", research_result)

        # =====================================================================
        # STAGE 2: Summarizer Agent
        # =====================================================================
        if on_stage_start:
            on_stage_start("Summarizer Agent")

        raw_summary = self.summarizer_agent.run(research_result)

        # Explicit Stage 2 Validation
        try:
            if isinstance(raw_summary, SummaryResult):
                summary_result = raw_summary
            elif isinstance(raw_summary, dict):
                summary_result = SummaryResult.model_validate(raw_summary)
            else:
                raise TypeError(
                    f"Stage 2 Error: Expected SummaryResult, received {type(raw_summary).__name__}"
                )
        except ValidationError as e:
            raise RuntimeError(
                f"Stage 2 Validation Failed: Summarizer Agent output is malformed: {e}"
            ) from e

        if on_stage_complete:
            on_stage_complete("Summarizer Agent", summary_result)

        # =====================================================================
        # STAGE 3: Reporter Agent
        # =====================================================================
        if on_stage_start:
            on_stage_start("Reporter Agent")

        raw_article = self.reporter_agent.run(summary_result)

        # Explicit Stage 3 Validation
        try:
            if isinstance(raw_article, NewsArticle):
                article = raw_article
            elif isinstance(raw_article, dict):
                article = NewsArticle.model_validate(raw_article)
            else:
                raise TypeError(
                    f"Stage 3 Error: Expected NewsArticle, received {type(raw_article).__name__}"
                )
        except ValidationError as e:
            raise RuntimeError(
                f"Stage 3 Validation Failed: Reporter Agent output is malformed: {e}"
            ) from e

        if on_stage_complete:
            on_stage_complete("Reporter Agent", article)

        return PipelineExecutionResult(
            topic=clean_topic,
            research_result=research_result,
            summary_result=summary_result,
            article=article,
        )
