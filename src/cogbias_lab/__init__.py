"""CogBias-Lab: A multi-agent framework for cognitive bias research in LLMs."""

__version__ = "0.1.0"

from cogbias_lab.agents.base import BaseAgent
from cogbias_lab.agents.confederate import ConfederateAgent
from cogbias_lab.agents.judge import JudgeAgent
from cogbias_lab.agents.subject import SubjectAgent
from cogbias_lab.personas.generator import Persona, PersonaGenerator
from cogbias_lab.utils.token_accountant import TokenAccountant

__all__ = [
    "BaseAgent",
    "SubjectAgent",
    "ConfederateAgent",
    "JudgeAgent",
    "PersonaGenerator",
    "Persona",
    "TokenAccountant",
]
