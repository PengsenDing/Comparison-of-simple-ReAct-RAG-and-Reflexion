from llm_client import LLMClient
from agent_tools import ToolExecutor, search

# 1. Grader Prompt: Determine if the retrieved content is relevant to the user's question
GRADER_PROMPT = """
You are a strict document grader.
Please determine whether the following retrieved document fragments contain the information needed to answer the user's question.

Retrieved Content:
{context}

User Question:
{question}

If the content is relevant and useful, please output only "YES".
If the content is completely irrelevant, please output only "NO".
"""

# 2. Generation Prompt
GENERATE_PROMPT = """
Answer the question based on the following filtered background information. If you don't know the answer, please say "I don't know" directly.

Background Information:
{context}

Question: {question}
"""

class SelfRAGAgent:
    def __init__(self, llm_client: LLMClient, tool_executor: ToolExecutor):
        self.llm = llm_client
        # We reuse the search tool as the retriever
        self.search_tool = tool_executor.getTool("Search")

    def run(self, question: str):
        print(f"\n--- [Self-RAG] Processing: {question} ---")

        # Step 1: Retrieve
        print("📥 Retrieving documents...")
        # Note: For simplicity, we treat the search results as one large document chunk.
        # Strict Self-RAG would retrieve multiple items and grade them individually; here is a simplified version.
        retrieved_docs = self.search_tool(question)
        
        # Step 2: Grade (Self-Correction/grading)
        print("⚖️ Grading relevance...")
        grade_messages = [{
            "role": "user", 
            "content": GRADER_PROMPT.format(context=retrieved_docs, question=question)
        }]
        # Turn off verbose to keep it clean
        grade_result = self.llm.think(grade_messages, verbose=False)
        print(f"📊 Grading Result: {grade_result}")

        # Step 3: Decide & Generate
        if "YES" in grade_result.upper():
            print("✅ Documents valid, generating answer...")
            gen_messages = [{
                "role": "user",
                "content": GENERATE_PROMPT.format(context=retrieved_docs, question=question)
            }]
            final_answer = self.llm.think(gen_messages)
            return final_answer
        else:
            print("❌ Document relevance low.")
            # Strategy: If documents are poor, Self-RAG can choose to fall back to pure LLM mode, or report an error.
            # For comparison, we try to let the model answer using its own knowledge, but mark it as uncertain.
            fallback_prompt = f"The retrieved information is insufficient to answer the question: {question}. Please try to answer using your general knowledge, and note that the source of information is uncertain."
            return self.llm.think([{"role": "user", "content": fallback_prompt}])

if __name__ == '__main__':
    llm = LLMClient()
    tools = ToolExecutor()
    tools.registerTool("Search", "Search", search)
    agent = SelfRAGAgent(llm, tools)
    agent.run("Who is the current President of the United States?")
