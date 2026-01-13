import time
from llm_client import LLMClient
from agent_tools import ToolExecutor, search
from rag_tools import retrieval_augmented_search
from ReAct import ReActAgent
from SelfRAG import SelfRAGAgent
from ReflexionQA import ReflexionQAAgent

# 1. Prepare Test Set
BENCHMARK_QUESTIONS = [
    # Fact Retrieval (ReAct and Self-RAG should excel)
    "Who is the winner of the 2023 Nobel Prize in Physics?",
    
    # RAG Specific Question (Testing KnowledgeBase, testing ReAct+RAG)
    "What is the difference between Sequence and Token variants in the RAG model?",
    
    # Logic Trap (Reflexion should excel)
    "If a white towel is put into the blue Red Sea, what will it become?",
    
    # Complex Reasoning
    "I am currently in Munich and want to go for a vacation to a place 10 degrees hotter than here. Recommend a European city and state the current temperature difference.",
]

# 2. Judge Prompt
JUDGE_PROMPT = """
You are an impartial judge. Please evaluate the quality of the Agent's answer to the user's question.

User Question: {question}
Agent Answer: {answer}

Please give a score from 0-10 and briefly explain the reason in one sentence.
Format: Score | Reason
"""

class Arena:
    def __init__(self):
        self.llm = LLMClient()
        
        # --- 1. Standard Tools ---
        self.tools_std = ToolExecutor()
        self.tools_std.registerTool("Search", "Google Search", search)
        
        # --- 2. RAG Enhanced Tools ---
        self.tools_rag = ToolExecutor()
        # Inherit standard tools
        self.tools_rag.registerTool("Search", "Google Search", search)
        # Register RAG Tool
        rag_desc = "A specialized RAG paper knowledge base. Contains precise definitions of technical details such as 'RAG-Sequence', 'RAG-Token', 'DPR', 'BART', etc. Must be used when the user asks about specific implementation details or architectural differences of the RAG model."
        self.tools_rag.registerTool("KnowledgeBase", rag_desc, retrieval_augmented_search)
        
        # Initialize Contestants
        self.agents = {
            "ReAct": ReActAgent(self.llm, self.tools_std, max_steps=5),
            "ReAct+RAG": ReActAgent(self.llm, self.tools_rag, max_steps=5), # New: ReAct with RAG capabilities
            "Self-RAG": SelfRAGAgent(self.llm, self.tools_std),
            "Reflexion": ReflexionQAAgent(self.llm, self.tools_std)
        }
        self.results = []

    def evaluate(self, question, answer):
        """Let LLM score the answer"""
        judge_msg = [{"role": "user", "content": JUDGE_PROMPT.format(question=question, answer=answer)}]
        # Force verbose=False, we only want the score
        return self.llm.think(judge_msg, verbose=False)

    def run_benchmark(self):
        print("🚀 Experiment Started!")
        
        for q_idx, question in enumerate(BENCHMARK_QUESTIONS):
            print(f"\n{'='*20} Question {q_idx+1}: {question} {'='*20}")
            
            for agent_name, agent in self.agents.items():
                print(f"\n🏁 [{agent_name}] Challenging...")
                start_time = time.time()
                
                # Run Agent
                try:
                    answer = agent.run(question)
                except Exception as e:
                    answer = f"Error: {e}"
                    print(f"❌ Error occurred: {e}")
                
                duration = time.time() - start_time
                
                # Judge Scoring
                score_reason = self.evaluate(question, answer)
                
                # Record and Print Results
                display_answer = (answer[:100] + "...") if answer else "No Answer"
                result = {
                    "Model": agent_name,
                    "Question": question,
                    "Answer": display_answer,
                    "Score": score_reason,
                    "Time": f"{duration:.2f}s"
                }
                self.results.append(result)
                print(f"⏱️ Time: {duration:.2f}s | 🏆 Score: {score_reason}")

        self.print_summary()

    def print_summary(self):
        print("\n\n📊 Final Experiment Report 📊")
        print(f"{'Model':<12} | {'Time':<8} | {'Score & Reason'}")
        print("-" * 60)
        for res in self.results:
            # Clean up newlines for table printing
            clean_score = res['Score'].replace('\n', ' ') if res['Score'] else "N/A"
            print(f"{res['Model']:<12} | {res['Time']:<8} | {clean_score}")

if __name__ == '__main__':
    arena = Arena()
    arena.run_benchmark()
