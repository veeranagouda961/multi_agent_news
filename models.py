"""
Data models for the Multi-Agent News Pipeline.
Defines structured schemas for each stage of the pipeline using Pydantic.
"""

from typing import List
from pydantic import BaseModel, Field, field_validator


class ResearchResult(BaseModel):
    """
    Structured research output produced by the Research Agent.
    Gathers core facts, potential sources, and raw findings without writing an article.
    """
    topic: str = Field(
        ...,
        description="The topic that was researched."
    )
    key_facts: List[str] = Field(
        ...,
        min_length=1,
        description="List of verified factual points discovered during research."
    )
    sources: List[str] = Field(
        default_factory=list,
        description="List of relevant publications, news agencies, or sources referenced."
    )
    raw_findings: str = Field(
        ...,
        description="Detailed notes, background context, and raw factual data."
    )

    @field_validator("topic", "raw_findings")
    @classmethod
    def validate_non_empty_str(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Field cannot be empty or whitespace only.")
        return v.strip()


class SummaryResult(BaseModel):
    """
    Structured summary output produced by the Summarizer Agent.
    Condenses research, filters out noise, and identifies the most critical points.
    """
    topic: str = Field(
        ...,
        description="The topic of the summarized news."
    )
    headline: str = Field(
        ...,
        description="Working headline summarizing the core event or subject."
    )
    summary: str = Field(
        ...,
        description="Concise 2-3 paragraph synthesis of the research data."
    )
    key_points: List[str] = Field(
        ...,
        min_length=1,
        description="Bulleted highlights of the top takeaways."
    )
    important_facts: List[str] = Field(
        ...,
        min_length=1,
        description="Crucial data points, statistics, dates, or confirmed developments."
    )

    @field_validator("topic", "headline", "summary")
    @classmethod
    def validate_non_empty_str(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Field cannot be empty or whitespace only.")
        return v.strip()


class NewsArticle(BaseModel):
    """
    Final structured news article produced by the Reporter Agent.
    Structured into headline, introduction, main body, conclusion, and sources.
    """
    headline: str = Field(
        ...,
        description="Catchy, professional news headline."
    )
    introduction: str = Field(
        ...,
        description="Journalistic lead paragraph setting up who, what, when, where, why."
    )
    body: str = Field(
        ...,
        description="Comprehensive narrative body covering developments, context, and impact."
    )
    conclusion: str = Field(
        ...,
        description="Concluding paragraph summarizing future outlook or concluding thoughts."
    )
    sources: List[str] = Field(
        default_factory=list,
        description="Referenced sources and attributions cited in the story."
    )

    @field_validator("headline", "introduction", "body", "conclusion")
    @classmethod
    def validate_non_empty_str(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Field cannot be empty or whitespace only.")
        return v.strip()
