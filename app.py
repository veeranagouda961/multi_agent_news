import sys

# Ensure UTF-8 stdout encoding on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from models import ResearchResult, SummaryResult, NewsArticle
from pipeline import NewsPipeline, PipelineExecutionResult



def print_banner():
    print("=" * 64)
    print("           MULTI-AGENT NEWS PIPELINE")
    print("  Research Agent  ->  Summarizer Agent  ->  Reporter Agent")
    print("=" * 64)


def display_research_stage(result: ResearchResult):
    print("\n" + "#" * 64)
    print(" [STAGE 1/3] RESEARCH AGENT RESULT (Structured Output)")
    print("#" * 64)
    print(f"Topic: {result.topic}")
    print("\n-- KEY FACTS GATHERED --")
    for i, fact in enumerate(result.key_facts, 1):
        print(f"  {i}. {fact}")
    
    print("\n-- SOURCES / ATTRIBUTIONS --")
    if result.sources:
        for s in result.sources:
            print(f"  - {s}")
    else:
        print("  - General public domain reporting")

    print("\n-- RAW RESEARCH FINDINGS & CONTEXT --")
    print(result.raw_findings.strip())
    print("-" * 64)


def display_summary_stage(result: SummaryResult):
    print("\n" + "#" * 64)
    print(" [STAGE 2/3] SUMMARIZER AGENT RESULT (Structured Output)")
    print("#" * 64)
    print(f"Topic: {result.topic}")
    print(f"Working Headline: {result.headline}")
    print("\n-- SYNTHESIZED SUMMARY --")
    print(result.summary.strip())

    print("\n-- KEY HIGHLIGHTS --")
    for i, point in enumerate(result.key_points, 1):
        print(f"  * {point}")

    print("\n-- IMPORTANT FACTS & DEVELOPMENTS --")
    for i, fact in enumerate(result.important_facts, 1):
        print(f"  * {fact}")
    print("-" * 64)


def display_article_stage(article: NewsArticle):
    print("\n" + "#" * 64)
    print(" [STAGE 3/3] REPORTER AGENT - FINAL NEWS ARTICLE")
    print("#" * 64)
    print(f"\nHEADLINE: {article.headline}")
    print("=" * len(article.headline) if len(article.headline) < 64 else "=" * 64)

    print(f"\n[LEAD / INTRODUCTION]\n{article.introduction.strip()}")
    print(f"\n[MAIN DEVELOPMENTS / BODY]\n{article.body.strip()}")
    print(f"\n[CONCLUSION & OUTLOOK]\n{article.conclusion.strip()}")

    if article.sources:
        print("\n[SOURCES & ATTRIBUTIONS]")
        for s in article.sources:
            print(f"  - {s}")
    print("#" * 64 + "\n")


def run_pipeline_for_topic(topic: str, pipeline: NewsPipeline):
    print(f"\n[INFO] Starting Multi-Agent Pipeline for topic: '{topic}'...")
    
    def on_start(stage_name: str):
        print(f"[*] Running {stage_name}...")

    def on_complete(stage_name: str, stage_result: object):
        print(f"[+] {stage_name} completed and output validated.")
        if isinstance(stage_result, ResearchResult):
            display_research_stage(stage_result)
        elif isinstance(stage_result, SummaryResult):
            display_summary_stage(stage_result)
        elif isinstance(stage_result, NewsArticle):
            display_article_stage(stage_result)

    execution_result: PipelineExecutionResult = pipeline.run(
        topic=topic,
        on_stage_start=on_start,
        on_stage_complete=on_complete,
    )
    print("[SUCCESS] Pipeline completed successfully!\n")
    return execution_result


def main():
    print_banner()

    try:
        pipeline = NewsPipeline()
    except Exception as e:
        print(f"\n[ERROR] Initialization failed: {e}")
        print("Please check your .env configuration and Azure OpenAI credentials.")
        sys.exit(1)

    while True:
        try:
            print("\nEnter a news topic (or 'exit' / 'quit' to stop):")
            topic = input("> ").strip()

            if not topic:
                print("Topic cannot be empty. Please enter a valid topic.")
                continue

            if topic.lower() in ("exit", "quit", "q"):
                print("\nExiting Multi-Agent News Pipeline. Goodbye!")
                break

            run_pipeline_for_topic(topic, pipeline)

        except KeyboardInterrupt:
            print("\n\nSession terminated by user. Goodbye!")
            break
        except Exception as err:
            print(f"\n[PIPELINE ERROR] An error occurred during execution:")
            print(f"  Details: {err}")
            print("  Please verify your network connection, API limits, or try another topic.")


if __name__ == "__main__":
    main()
