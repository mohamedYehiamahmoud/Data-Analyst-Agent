# Data Analyst Agent

A collection of agentic data-analysis prototypes that use large language models and Python tools to turn natural-language questions into analysis, visualizations, and structured reports.

The repository currently contains several approaches to the same engineering problem: letting an AI system reason about tabular data while keeping the analysis workflow explicit and inspectable.

## Implementations

### AutoAnalysis
**File:** `AutoAnalysis.ipynb`

The most complete workflow in this repository.

It uses **LangGraph + LangChain + Groq** to build a stateful analysis pipeline with:

1. Query relevance checking
2. Query rewriting for dataframe operations
3. Python code generation
4. Generated-code safety screening
5. Code execution
6. Error-aware regeneration
7. Markdown report generation
8. Visualization support

The workflow keeps the intermediate state explicit, making it easier to inspect and extend each stage.

### Agentic AI Analyst
**File:** `Agentic_AI_Analyst.ipynb`

A simpler report-generation workflow using **LangChain + Groq**. It prepares a retail dataset, summarizes the available data, and asks an LLM to produce a business-oriented analysis report.

### Retail Data Analyst Agent
**File:** `AI_Retail_Data_Analyst_Agent.ipynb`

An experiment using **smolagents** with a local **Qwen 2.5 3B Instruct** model through Hugging Face Transformers. The agent performs exploratory analysis on retail data and can use Python data-science libraries for calculations and visualizations.

### Additional Experiments

- `local_analytic_agent.ipynb`
- `smolagents_csv_analyst.ipynb`

These notebooks contain additional experiments around local and agentic data analysis.

## Architecture

```text
Natural-language question
        |
        v
Query relevance check
        |
        v
Query rewriting
        |
        v
LLM-generated Python analysis
        |
        v
Safety screening
        |
        +------ unsafe ------> regenerate
        |
        v
Execute analysis
        |
        +------ error -------> regenerate
        |
        v
Generate report + visualizations
```

## Main Technologies

- Python
- Pandas
- Matplotlib / Seaborn
- LangChain
- LangGraph
- Groq
- smolagents
- Hugging Face Transformers
- Pydantic

## Getting Started

Create a Python environment and run `pip install -r requirements.txt`. Versions are not pinned yet. The Colab-specific cells (Drive mount, secrets) run only in Google Colab.

For the Groq-based workflows, provide a `GROQ_API_KEY` through your environment or notebook secret store.

Example:

```bash
export GROQ_API_KEY="your-key"
```

Then open one of the notebooks with Jupyter or Google Colab.

## Security Note

The AutoAnalysis workflow includes an LLM-based safety check before executing generated Python code. This is a **validation layer, not a security sandbox**.

Do not execute generated code against sensitive systems or untrusted environments without additional isolation such as containers, restricted permissions, and network controls.

## Project Status

This repository is an engineering/learning project. The current focus is experimenting with reliable agentic workflows for data analysis rather than presenting a production-hardened platform.

## Future Improvements

- isolated code execution
- automated tests
- pinned dependency versions
- structured tool interfaces
- better evaluation of generated analyses
- packaging the workflow as an API or service
