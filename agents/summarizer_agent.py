"""
Summarizer Agent for the Multi-Agent News Pipeline.
Specialized in distilling raw research into a structured, noise-free summary.
"""

import json
from typing import List, Dict
from models import ResearchResult, SummaryResult
from llm import call_structured_llm


SUMMARIZER_AGENT_SYSTEM_PROMPT = """You are a Senior News Intelligence Summarization Specialist in a multi-agent news organization.

YOUR CORE RESPONSIBILITIES:
1. Carefully analyze ONLY the provided ResearchResult data.
2. Condense the research into a coherent, high-density summary.
3. Filter out noise, redundancies, and peripheral details.
4. Extract the most critical key points and verified important facts.
5. Create a concise working headline that captures the essence of the event.

CRITICAL GUARDRAILS & BOUNDARIES:
- You are a SUMMARIZER, NOT A REPORTER OR FINAL ARTICLE WRITER.
- DO NOT invent, assume, or incorporate facts outside the provided ResearchResult.
- DO NOT write the final full news article (introduction, narrative body, conclusion).
- Return ONLY the structured summary matching the SummaryResult schema.
"""


class SummarizerAgent:
    """Agent responsible for distilling research findings into focused summary data."""

    def __init__(self, temperature: float = 1.0):
        self.temperature = temperature

    def run(self, research_result: ResearchResult) -> SummaryResult:
        """
        Synthesizes structured research findings into a concise SummaryResult.

        Args:
            research_result: Validated ResearchResult from the Research Agent.

        Returns:
            A validated SummaryResult instance.

        Raises:
            TypeError: If input is not a valid ResearchResult instance.
            RuntimeError: If summarization generation or validation fails.
        """
        if not isinstance(research_result, ResearchResult):
            raise TypeError(
                f"SummarizerAgent expected an instance of ResearchResult, got {type(research_result).__name__}"
            )

        research_payload = {
            "topic": research_result.topic,
            "key_facts": research_result.key_facts,
            "sources": research_result.sources,
            "raw_findings": research_result.raw_findings,
        }

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": SUMMARIZER_AGENT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Please summarize and condense the following structured research findings:\n\n"
                    f"RESEARCH DATA:\n{json.dumps(research_payload, indent=2)}\n\n"
                    f"Distill this data into a working headline, a 2-3 paragraph summary, bulleted key points, "
                    f"and critical important facts. Base your response strictly on the provided research data."
                ),
            },
        ]

        result = call_structured_llm(
            messages=messages,
            response_model=SummaryResult,
            temperature=self.temperature,
        )

        if not result.topic:
            result.topic = research_result.topic

        return result
