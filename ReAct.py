import re
from llm_client import LLMClient
from agent_tools import ToolExecutor, search

REACT_PROMPT_TEMPLATE = """
Please note that you are an intelligent assistant capable of calling external tools.

Available tools are as follows:
{tools}

Please respond strictly according to the following format:

Thought: Your reasoning process, used to analyze the problem, break down the task, and plan the next action.
    Action: The action you decide to take, which must be one of the following formats:
    - `{{tool_name}}[{{tool_input}}]`: Call an available tool.
    - `Finish[Final Answer]`: When you believe you have obtained the final answer, put the answer directly in the square brackets.

    
    Now, please start solving the following problem:
Question: {question}
History: {history}
"""

class ReActAgent:
    def __init__(self, llm_client: LLMClient, tool_executor: ToolExecutor, max_steps: int = 5):
        self.llm_client = llm_client
        self.tool_executor = tool_executor
        # Set the maximum number of steps to 10
        self.max_steps = 10
        self.history = []

    def run(self, question: str):
        self.history = []
        current_step = 0

        while current_step < self.max_steps:
            current_step += 1
            print(f"\n--- Step {current_step} ---")

            tools_desc = self.tool_executor.getAvailableTools()
            history_str = "\n".join(self.history)
            prompt = REACT_PROMPT_TEMPLATE.format(tools=tools_desc, question=question, history=history_str)

            messages = [{"role": "user", "content": prompt}]
            response_text = self.llm_client.think(messages=messages)
            if not response_text:
                print("Error: LLM failed to return a valid response."); break

            thought, action = self._parse_output(response_text)
            if thought: print(f"🤔 Thought: {thought}")
            if not action: print("Warning: Failed to parse valid Action, process terminated."); break
            
            if action.lower().startswith("finish"):
                final_answer = self._parse_action_input(action)
                print(f"🎉 Final Answer: {final_answer}")
                return final_answer
            
            tool_name, tool_input = self._parse_action(action)
            if not tool_name or not tool_input:
                self.history.append("Observation: Invalid Action format, please check."); continue

            print(f"🎬 Action: {tool_name}[{tool_input}]")
            tool_function = self.tool_executor.getTool(tool_name)
            observation = tool_function(tool_input) if tool_function else f"Error: Tool named '{tool_name}' not found."
            
            print(f"👀 Observation: {observation}")
            self.history.append(f"Action: {action}")
            self.history.append(f"Observation: {observation}")

        print("Maximum steps reached, process terminated.")
        return None

    def _parse_output(self, text: str):
        thought_match = re.search(r"Thought: (.*)", text)
        action_match = re.search(r"Action: (.*)", text)
        thought = thought_match.group(1).strip() if thought_match else None
        action = action_match.group(1).strip() if action_match else None
        return thought, action

    def _parse_action(self, action_text: str):
        # Optimization: Compatible with Search["query"] or Search [query] or Search[query]
        # Remove potential quotes and allow spaces before brackets
        match = re.match(r"(\w+)\s*\[[\"']?(.*?)[\"']?\]", action_text)
        if match:
            return match.group(1), match.group(2)
        
        # Fallback strategy: If regex matching fails, try simple string splitting (for very disobedient models)
        if "[" in action_text and "]" in action_text:
            try:
                tool_name = action_text.split("[")[0].strip()
                tool_input = action_text.split("[")[1].split("]")[0].strip().strip('"').strip("'")
                return tool_name, tool_input
            except:
                pass
                
        return None, None

    def _parse_action_input(self, action_text: str):
        match = re.match(r"\w+\s*\[(.*)\]", action_text)
        return match.group(1) if match else ""

if __name__ == '__main__':
    llm = LLMClient()
    tool_executor = ToolExecutor()
    search_desc = "A web search engine. Use this tool when you need to answer questions about current events, facts, or information not found in your knowledge base."
    tool_executor.registerTool("Search", search_desc, search)
    agent = ReActAgent(llm_client=llm, tool_executor=tool_executor)
    question = "Which is Huawei's latest phone? What are its main selling points?"
    agent.run(question)
