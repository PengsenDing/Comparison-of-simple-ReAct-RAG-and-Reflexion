# RAG & Agent Approaches Comparison

This repository contains implementations and comparisons of various Generative AI patterns, specifically focusing on Retrieval-Augmented Generation (RAG) and Agentic workflows. It serves as an educational resource and a benchmarking tool to understand how different architectures perform on specific types of queries.


## 📂 Project Structure

- `benchmark.py`: **Main Entry Point**. Runs a comparative evaluation of ReAct, ReAct+RAG, Self-RAG, and Reflexion agents against a set of diverse questions.
- `llm_client.py`: A wrapper around the OpenAI-compatible API to handle LLM calls.
- `ReAct.py`: Base implementation of the ReAct agent.
- `ReAct_RAG.py`: Implementation of ReAct enhanced with RAG tools.
- `SelfRAG.py`: Implementation of the Self-RAG workflow.
- `ReflexionQA.py`: Implementation of the Reflexion (Self-Correction) pattern.
- `agent_tools.py`: Standard tools definitions (e.g., Web Search).
- `rag_tools.py`: Simulated RAG Knowledge Base tools.

## 🛠️ Setup & Installation

1.  **Clone the repository**
2.  **Install Dependencies**
    Ensure you have Python installed, then install the required packages:
    ```bash
    pip install -r requirements.txt
    ```
    Or manually:
    ```bash
    pip install openai python-dotenv google-search-results numpy
    ```
    change to requirements.txt
    how to set up .env file?

3.  **Configure Environment Variables**
    Create a `.env` file in the root directory with your LLM provider details. This project is compatible with OpenAI, Azure OpenAI, vLLM, or any other OpenAI-compatible API.

    ```env
    LLM_API_KEY=your_api_key_here
    LLM_BASE_URL=https://api.openai.com/v1  # or your local/custom endpoint
    LLM_MODEL_ID=gpt-4o  # or your preferred model
    LLM_TIMEOUT=60
    
    # Required for Web Search tool (SerpApi)
    SERPAPI_API_KEY=your_serpapi_key_here
    ```

## 🏃 Usage

### Running the Comparative Benchmark
To see all agents compete on a standard set of questions:

```bash
python benchmark.py
```
This will:
1.  Run each agent on questions designed to test different capabilities (Fact Retrieval, RAG Specific, Logic, Reasoning).
2.  Use an LLM-as-a-Judge to score the answers.
3.  Print a final report with execution time and quality scores.

### Running Individual Agents
You can run specific implementations directly to see their internal thought processes:

```bash
# Run ReAct Agent + RAG Demo
python ReAct_RAG.py

# Run Self-RAG Demo
python SelfRAG.py

# Run Reflexion Demo
python ReflexionQA.py
```

### Running "Lost in the Middle" Experiment
To test your LLM's ability to retrieve information from different positions in the context window:

```bash
python lost_in_middle_eval.py
```

## 📝 Benchmark Categories

The benchmark (`benchmark.py`) tests agents on:
-   **Fact Retrieval**: "Who is the winner of the 2023 Nobel Prize in Physics?"
-   **RAG Specific**: "What is the difference between Sequence and Token variants in the RAG model?" (Requires accessing the specific KnowledgeBase tool).
-   **Logic Trap**: "If a white towel is put into the blue Red Sea, what will it become?" (Tests ability to overcome semantic traps).
-   **Complex Reasoning**: Recommendation tasks requiring multi-step thinking.
