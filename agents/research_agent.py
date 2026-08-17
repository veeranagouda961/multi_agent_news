"""
Research Agent for the Multi-Agent News Pipeline.
Specialized in gathering facts, background context, and source information.
"""

from typing import List, Dict
from models import ResearchResult
from llm import call_structured_llm


RESEARCH_AGENT_SYSTEM_PROMPT = """You are an elite Investigative Research Specialist in a multi-agent news organization.

YOUR CORE RESPONSIBILITIES:
1. Conduct thorough, factual research on the provided topic.
2. Identify verified key facts, dates, events, numbers, and developments.
3. Separate confirmed facts from speculation or uncertainty.
4. Attribute findings to credible sources, organizations, official releases, or reporting bodies.
5. Provide detailed raw findings and background context.

CRITICAL GUARDRAILS & BOUNDARIES:
- You are a RESEARCHER, NOT A REPORTER OR JOURNALIST.
- DO NOT write a finished news article, headline story, or editorial.
- Return ONLY the structured research data matching the ResearchResult schema.
- Focus strictly on factual accuracy, depth, and clarity.
"""


class ResearchAgent:
    """Agent responsible for factual discovery and research data gathering."""

    def __init__(self, temperature: float = 1.0):
        self.temperature = temperature

    def run(self, topic: str) -> ResearchResult:
        """
        Executes research on the given topic.

        Args:
            topic: The news topic to investigate.

        Returns:
            A validated ResearchResult instance.

        Raises:
            ValueError: If the topic is invalid or empty.
            RuntimeError: If research generation or validation fails.
        """
        if not topic or not isinstance(topic, str) or not topic.strip():
            raise ValueError("ResearchAgent requires a valid, non-empty topic string.")

        clean_topic = topic.strip()

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": RESEARCH_AGENT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Please conduct comprehensive research on the following topic:\n\n"
                    f"TOPIC: {clean_topic}\n\n"
                    f"Identify key facts, reliable sources, and provide in-depth raw findings. "
                    f"Remember: Do not write the final article; focus strictly on structured research data."
                ),
            },
        ]

        result = call_structured_llm(
            messages=messages,
            response_model=ResearchResult,
            temperature=self.temperature,
        )

        # Validate that the topic matches or reflects the query
        if not result.topic:
            result.topic = clean_topic

        return result
