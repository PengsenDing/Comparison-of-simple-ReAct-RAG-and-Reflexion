from llm_client import LLMClient
from agent_tools import ToolExecutor, search

# First Attempt Prompt
FIRST_ATTEMPT_PROMPT = """
Please answer the following question. You can use your general knowledge, and if necessary, you can assume you have access to search tools (but for this stage, please directly provide what you think is the best draft answer).
Question: {question}
"""

# Critic/Reflection Prompt
CRITIC_PROMPT = """
You are a harsh critic. Please check if the "Current Answer" above accurately answers the "User Question".
Please list logical errors, missing facts, or ambiguities in the answer.
If there are no errors, please output "No error" directly.

User Question: {question}
Current Answer: {answer}
"""

# Refine/Rewrite Prompt
REWRITE_PROMPT = """
You are an intelligent assistant. Please improve your answer based on the "Critique".

User Question: {question}
Old Answer: {old_answer}
Critique: {critique}

Please output the improved final answer.
"""

class ReflexionQAAgent:
    def __init__(self, llm_client: LLMClient, tool_executor: ToolExecutor, max_retries=2):
        self.llm = llm_client
        self.tools = tool_executor # Reflexion can also combine tools, but here we mainly test its reasoning correction capability
        self.max_retries = max_retries

    def run(self, question: str):
        print(f"\n--- [Reflexion] Processing: {question} ---")

        # 1. Draft
        messages = [{"role": "user", "content": FIRST_ATTEMPT_PROMPT.format(question=question)}]
        current_answer = self.llm.think(messages)
        
        for i in range(self.max_retries):
            print(f"\n--- Reflection Round {i+1}/{self.max_retries} ---")
            
            # 2. Critique
            print("🤔 Self-reflecting...")
            critic_msg = [{"role": "user", "content": CRITIC_PROMPT.format(question=question, answer=current_answer)}]
            critique = self.llm.think(critic_msg, verbose=False) # Do not print critique process to keep it clean
            print(f"💡 Critique: {critique}")

            if "没有错误" in critique or "No error" in critique:
                print("✅ Answer passed review.")
                break
            
            # 3. Refine
            print("✏️ Refining answer based on feedback...")
            rewrite_msg = [{"role": "user", "content": REWRITE_PROMPT.format(
                question=question, old_answer=current_answer, critique=critique
            )}]
            current_answer = self.llm.think(rewrite_msg)

        return current_answer

if __name__ == '__main__':
    llm = LLMClient()
    # Even if search is not used directly, pass it in for interface consistency
    tools = ToolExecutor() 
    agent = ReflexionQAAgent(llm, tools)
    agent.run("I have 3 apples, ate one, and bought two more. How many do I have now?")
