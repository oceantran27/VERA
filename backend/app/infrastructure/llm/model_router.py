"""
Model routing utility.
Routes LLM calls to cheap or expensive models depending on step requirements.
"""
from app.config import settings


class ModelRouter:
    """
    Decides the correct model name based on current pipeline step.
    """
    @staticmethod
    def get_model_for_step(step_name: str) -> str:
        """
        Returns model string (e.g. gpt-4o-mini vs. claude-3-5-sonnet).
        """
        cheap_steps = {
            "query_decomposition",
            "metadata_provenance_caching",
            "fulltext_availability_checking",
            "paper_classification"
        }
        
        if step_name in cheap_steps:
            return settings.CHEAP_LLM_MODEL
        return settings.EXPENSIVE_LLM_MODEL
