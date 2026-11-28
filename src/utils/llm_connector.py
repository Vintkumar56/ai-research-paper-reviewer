"""
Simplified LLM connector for local Ollama integration.

This system runs entirely on local Ollama and requires no API keys.
All LLM operations are performed locally using direct API calls.
"""

import os
import requests
import json
from typing import Optional, Dict, Any


class LLMConnector:
    """
    Simplified LLM connector for the research paper review system.
    
    This class provides a clean interface to Ollama using direct API calls
    without any external dependencies like langchain or CrewAI.
    """
    
    def __init__(self, 
                 model_name: str = "llama3",
                 base_url: str = "http://localhost:11434",
                 temperature: float = 0.7,
                 top_p: float = 0.9):
        """
        Initialize LLM connector.
        
        Args:
            model_name: Name of the Ollama model
            base_url: Base URL for Ollama API
            temperature: Temperature for generation
            top_p: Top-p sampling parameter
        """
        self.model_name = model_name
        self.base_url = base_url
        self.temperature = temperature
        self.top_p = top_p
        
        # Check if Ollama is available
        self._check_ollama_availability()
    
    def _check_ollama_availability(self):
        """Check if Ollama is running and the model is available."""
        try:
            # Check if Ollama is running
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            response.raise_for_status()
            
            # Check if the model is available
            models = response.json().get('models', [])
            model_names = [model['name'].split(':')[0] for model in models]
            
            if self.model_name not in model_names:
                print(f"⚠️  Warning: Model '{self.model_name}' not found in Ollama")
                print(f"💡 Available models: {', '.join(model_names)}")
                print(f"📥 Install model with: ollama pull {self.model_name}")
            else:
                print(f"✅ Ollama is running with model '{self.model_name}' available")
                
        except requests.exceptions.RequestException:
            print("❌ Cannot connect to Ollama")
            print("💡 Make sure Ollama is running: ollama serve")
            print("📥 Install Ollama: https://ollama.ai/download")
            raise ConnectionError("Ollama is not available")
    
    def generate(self, prompt: str, max_tokens: int = 1000) -> str:
        """
        Generate text using Ollama.
        
        Args:
            prompt: Input prompt for generation
            max_tokens: Maximum tokens to generate
            
        Returns:
            Generated text response
        """
        try:
            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                    "num_predict": max_tokens
                }
            }
            
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=300  # 5 minute timeout
            )
            response.raise_for_status()
            
            result = response.json()
            return result.get('response', '')
            
        except requests.exceptions.RequestException as e:
            raise Exception(f"Failed to generate text: {str(e)}")
        except Exception as e:
            raise Exception(f"Unexpected error during generation: {str(e)}")
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the current model.
        
        Returns:
            Dictionary with model information
        """
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            response.raise_for_status()
            
            models = response.json().get('models', [])
            for model in models:
                if model['name'].startswith(self.model_name):
                    return {
                        "name": model['name'],
                        "size": model.get('size', 'Unknown'),
                        "modified": model.get('modified_at', 'Unknown'),
                        "digest": model.get('digest', 'Unknown')[:16] + '...' if model.get('digest') else 'Unknown'
                    }
            
            return {"error": f"Model '{self.model_name}' not found"}
            
        except Exception as e:
            return {"error": f"Failed to get model info: {str(e)}"}
    
    def test_connection(self) -> bool:
        """
        Test the connection to Ollama.
        
        Returns:
            True if connection is successful, False otherwise
        """
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            response.raise_for_status()
            return True
        except:
            return False
