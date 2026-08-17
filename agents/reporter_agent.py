"""
Reporter Agent for the Multi-Agent News Pipeline.
Specialized in writing comprehensive, professional journalistic news articles based on summary data.
"""

import json
from typing import List, Dict
from models import SummaryResult, NewsArticle
from llm import call_structured_llm


REPORTER_AGENT_SYSTEM_PROMPT = """You are a Pulitzer Prize-winning Senior News Reporter and Editor.

YOUR CORE RESPONSIBILITIES:
1. Write a complete, polished, highly professional news article based EXCLUSIVELY on the provided SummaryResult.
2. Structure the article properly:
   - Headline: Compelling, accurate, non-clickbait headline.
   - Introduction: Engaging journalistic lead (inverted pyramid style: who, what, when, where, why).
   - Body: Detailed multi-paragraph narrative covering the key developments, quotes/facts, context, and implications.
   - Conclusion: Thoughtful wrap-up outlining next steps, future outlook, or broader impact.
   - Sources: Relevant source attributions cited or carried over from the summary context.
3. Maintain an objective, balanced, and authoritative journalistic voice.

CRITICAL GUARDRAILS & BOUNDARIES:
- You are a WRITER/REPORTER, NOT A RESEARCHER.
- DO NOT perform independent research or hallucinate unverified facts not supported by the summary.
- Adhere strictly to the facts present in the SummaryResult.
- Return ONLY the structured NewsArticle matching the schema.
"""


class ReporterAgent:
    """Agent responsible for crafting the final professional news article."""

    def __init__(self, temperature: float = 1.0):
        self.temperature = temperature

    def run(self, summary_result: SummaryResult) -> NewsArticle:
        """
        Transforms structured summary data into a full journalistic news article.

        Args:
            summary_result: Validated SummaryResult from the Summarizer Agent.

        Returns:
            A validated NewsArticle instance.

        Raises:
            TypeError: If input is not a valid SummaryResult instance.
            RuntimeError: If article generation or validation fails.
        """
        if not isinstance(summary_result, SummaryResult):
            raise TypeError(
                f"ReporterAgent expected an instance of SummaryResult, got {type(summary_result).__name__}"
            )

        summary_payload = {
            "topic": summary_result.topic,
            "headline_draft": summary_result.headline,
            "summary": summary_result.summary,
            "key_points": summary_result.key_points,
            "important_facts": summary_result.important_facts,
        }

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": REPORTER_AGENT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Please write a full, professional news article based on the following verified summary data:\n\n"
                    f"SUMMARY DATA:\n{json.dumps(summary_payload, indent=2)}\n\n"
                    f"Ensure the article includes a strong headline, compelling lead introduction, comprehensive body, "
                    f"clear conclusion, and referenced sources. Strictly stick to the facts provided."
                ),
            },
        ]

        result = call_structured_llm(
            messages=messages,
            response_model=NewsArticle,
            temperature=self.temperature,
        )

        return result
