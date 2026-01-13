from ReAct import ReActAgent
from llm_client import LLMClient
from rag_tools import retrieval_augmented_search
from agent_tools import ToolExecutor, search

"""
ReAct + RAG Agent Implementation
================================

This script implements an Agent that combines the ReAct reasoning paradigm with Retrieval-Augmented Generation (RAG).
According to the paper "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (Lewis et al., 2020):

1. **Parametric Memory**: The LLM itself (BART in paper, GPT in this script) serves as the generator.
2. **Non-Parametric Memory**: The external knowledge base accessed via a Retriever (DPR in paper, simulated here).

The Agent follows the ReAct loop:
- **Thought**: Reasons about what information is needed.
- **Action**: Calls the "KnowledgeBase" tool (Retriever).
- **Observation**: Receives retrieved documents (top-K docs).
- **Generation**: Uses the retrieved context to answer the question.

This maps to the RAG-Sequence/Token model where the generation is conditioned on the retrieved documents z: p(y|x, z).
"""

if __name__ == '__main__':
    # 1. Initialize LLM Client (Parametric Memory / Generator)
    llm = LLMClient()
    
    # 2. Initialize Tool Executor
    tool_executor = ToolExecutor()
    
    # 3. Register Standard Search Tool (General Web Search)
    search_desc = "A web search engine. Used to find the latest current events or general information not found in the RAG knowledge base."
    tool_executor.registerTool("Search", search_desc, search)
    
    # 4. Register RAG Retrieval Tool (Non-Parametric Memory / Retriever)
    # This is a key step: We expose "Retrieval" as an Action to the Agent.
    # Corresponds to "Retriever: DPR" in the paper, here we use the 'retrieval_augmented_search' function.
    rag_desc = (
        "A specialized RAG paper knowledge base. Contains precise definitions of technical details such as 'RAG-Sequence', 'RAG-Token', 'DPR', 'BART', etc. "
        "Must be used when the user asks about specific implementation details or architectural differences of the RAG model."
    )
    tool_executor.registerTool("KnowledgeBase", rag_desc, retrieval_augmented_search)

    # 5. Initialize Agent
    # ReActAgent is responsible for coordinating the Thought -> Action -> Observation loop
    agent = ReActAgent(llm_client=llm, tool_executor=tool_executor)
    
    # 6. Run Example
    # Question Design: This question involves specific details from the RAG paper (Sequence vs Token), forcing the Agent to use the KnowledgeBase.
    question = "Based on the description in the RAG paper, what are the main differences in generation probability calculation between RAG-Sequence and RAG-Token models?"
    
    print(f"🤖 User Question: {question}")
    agent.run(question)
