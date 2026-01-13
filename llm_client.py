import os
from openai import OpenAI
from dotenv import load_dotenv
from typing import List, Dict

# Load environment variables from .env file
load_dotenv()

class LLMClient:
    """
    LLM client customized for the book "Hello Agents".
    It is used to call any service compatible with the OpenAI interface and defaults to using streaming responses.
    """
    def __init__(self, model: str = None, apiKey: str = None, baseUrl: str = None, timeout: int = None):
        """
        Initialize the client. Prioritize using passed arguments; if not provided, load from environment variables.
        """
        self.model = model or os.getenv("LLM_MODEL_ID")
        apiKey = apiKey or os.getenv("LLM_API_KEY")
        baseUrl = baseUrl or os.getenv("LLM_BASE_URL")
        timeout = timeout or int(os.getenv("LLM_TIMEOUT", 60))
        
        if not all([self.model, apiKey, baseUrl]):
            raise ValueError("Model ID, API Key, and Base URL must be provided or defined in the .env file.")

        self.client = OpenAI(api_key=apiKey, base_url=baseUrl, timeout=timeout)

    def think(self, messages: List[Dict[str, str]], temperature: float = 0, verbose: bool = True) -> str:
        """
        Call the Large Language Model to think.
        verbose: If False, do not print streaming output, only return the result.
        """
        if verbose:
            print(f"🧠 Calling {self.model} model...")
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                stream=True,
            )
            
            collected_content = []
            for chunk in response:
                content = chunk.choices[0].delta.content or ""
                if verbose:
                    print(content, end="", flush=True)
                collected_content.append(content)
            
            if verbose:
                print()  # Newline
            return "".join(collected_content)

        except Exception as e:
            print(f"❌ Error occurred while calling LLM API: {e}")
            return None

# --- Client Usage Example ---
if __name__ == '__main__':
    try:
        llmClient = LLMClient()
        
        exampleMessages = [
            {"role": "system", "content": "You are a helpful assistant that writes Python code."},
            {"role": "user", "content": "Write a quick sort algorithm"}
        ]
        
        print("--- Calling LLM ---")
        responseText = llmClient.think(exampleMessages)
        if responseText:
            print("\n\n--- Full Model Response ---")
            print(responseText)

    except ValueError as e:
        print(e)