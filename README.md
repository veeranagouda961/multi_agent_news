# Day 16 Assignment 2: Multi-Agent News Pipeline

A coordinated, sequential multi-agent news generation system built with Python, Azure OpenAI, and strict Pydantic model validation.

---

## Architecture Overview

The system features three specialized AI agents that execute in a deterministic sequential pipeline. Each stage strictly enforces single-responsibility boundaries and validates intermediate data before passing it to the downstream agent.

```
+------------------+
| User News Topic  |
+------------------+
         |
         v
+------------------+
|  Research Agent  |  <-- Gathers verified facts, sources, and detailed raw findings
+------------------+
         |
         v (Strict Pydantic Validation: ResearchResult)
+------------------+
| Summarizer Agent |  <-- Distills findings, removes noise, extracts critical highlights
+------------------+
         |
         v (Strict Pydantic Validation: SummaryResult)
+------------------+
|  Reporter Agent  |  <-- Writes polished journalistic news article (Intro, Body, Conclusion)
+------------------+
         |
         v (Strict Pydantic Validation: NewsArticle)
+------------------+
| Final News Story |
+------------------+
```

---

## Agent Responsibilities & Guardrails

| Agent | Input Schema | Output Schema | Primary Responsibility | Strict Boundaries |
| :--- | :--- | :--- | :--- | :--- |
| **Research Agent** (`agents/research_agent.py`) | `topic: str` | `ResearchResult` | Investigates news topic, collects verified key facts, context, and sources. | Does **not** write headlines, summaries, or articles. |
| **Summarizer Agent** (`agents/summarizer_agent.py`) | `ResearchResult` | `SummaryResult` | Condenses research, strips noise/redundancies, extracts top takeaways. | Does **not** perform external research or write full articles; uses **only** supplied `ResearchResult`. |
| **Reporter Agent** (`agents/reporter_agent.py`) | `SummaryResult` | `NewsArticle` | Crafts a professional, neutral journalistic article with headline, lead, body, and conclusion. | Does **not** perform research or invent facts outside the supplied `SummaryResult`. |

---

## Structured Data Models (`models.py`)

Every artifact passed between agents is defined and validated using **Pydantic**:

### 1. `ResearchResult`
- `topic` (`str`): The topic researched.
- `key_facts` (`List[str]`): List of verified factual statements.
- `sources` (`List[str]`): Cited organizations, agencies, or publications.
- `raw_findings` (`str`): Comprehensive research notes and context.

### 2. `SummaryResult`
- `topic` (`str`): The news topic.
- `headline` (`str`): Working summary headline.
- `summary` (`str`): Synthesized overview.
- `key_points` (`List[str]`): Bulleted highlights.
- `important_facts` (`List[str]`): Crucial data points and developments.

### 3. `NewsArticle`
- `headline` (`str`): Final journalistic headline.
- `introduction` (`str`): Journalistic lead paragraph (who, what, when, where, why).
- `body` (`str`): Detailed narrative covering key developments and context.
- `conclusion` (`str`): Outlook and concluding analysis.
- `sources` (`List[str]`): Attributed sources.

---

## Project Structure

```
multi_agent_news/
├── agents/
│   ├── __init__.py             # Agent exports
│   ├── research_agent.py       # Research Specialist Agent
│   ├── summarizer_agent.py     # News Summarizer Agent
│   └── reporter_agent.py       # Professional News Reporter Agent
├── models.py                   # Pydantic schemas (ResearchResult, SummaryResult, NewsArticle)
├── llm.py                      # Azure OpenAI client and structured parsing engine
├── pipeline.py                 # Sequential pipeline orchestrator with stage validation
├── app.py                      # Interactive terminal CLI application
├── test_pipeline.py            # Comprehensive automated test suite
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── .env.example                # Environment variables template
├── .env                        # Local credentials (ignored by git)
└── .gitignore                  # Git ignore rules
```

---

## Setup & Installation

### 1. Prerequisites
- Python 3.10+
- Azure OpenAI resource with a deployed chat model (e.g., `gpt-4o`, `gpt-4o-mini`, etc.)

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and fill in your Azure OpenAI credentials:
```bash
cp .env.example .env
```

Edit `.env`:
```ini
AZURE_OPENAI_ENDPOINT=https://<your-resource-name>.openai.azure.com/
AZURE_OPENAI_API_KEY=<your-azure-openai-api-key>
AZURE_OPENAI_API_VERSION=2024-02-15-preview
AZURE_OPENAI_DEPLOYMENT=gpt-4o
```

---

## Running the Application

### Interactive Terminal App
Launch the CLI interface:
```bash
python app.py
```

Example prompt:
```
================================================================
           MULTI-AGENT NEWS PIPELINE
  Research Agent  ->  Summarizer Agent  ->  Reporter Agent
================================================================

Enter a news topic (or 'exit' / 'quit' to stop):
> Breakthroughs in Quantum Computing in 2026
```

The terminal will step-by-step display:
1. **Stage 1**: Research Agent output (`ResearchResult`) with key facts and sources.
2. **Stage 2**: Summarizer Agent output (`SummaryResult`) with synthesized highlights.
3. **Stage 3**: Reporter Agent final news story (`NewsArticle`) formatted into headline, lead, body, and conclusion.

---

## Running the Automated Test Suite

Run the full verification suite covering schema validation, boundary isolation, malformed data rejection, and end-to-end live multi-agent execution:

```bash
python test_pipeline.py
```

---

## Assignment Concepts Demonstrated

1. **Sequential Multi-Agent Architecture**: Real pipeline coordination where agents depend on validated upstream outputs.
2. **Strict Separation of Concerns**: Each agent has constrained system prompts and narrow functional scopes.
3. **Schema-Driven Boundaries**: Using Pydantic models to guarantee contracts between agents.
4. **Resilient Error Handling**: Malformed data or API errors fail loudly and cleanly before corrupting downstream tasks.
5. **Secure Configuration**: No hardcoded credentials; fully driven by `.env` with strict `.gitignore` rules.

Example Topics to Try
You can type any news topic into your terminal prompt, such as:

Space & Science: James Webb Space Telescope discoveries in deep space
AI & Tech: Next-generation humanoid robotics developments in 2026
Clean Energy: Commercial nuclear fusion milestones and breakthroughs
Environment: Global renewable energy transition and grid storage advances
Cybersecurity: Post-quantum cryptography standards and implementation