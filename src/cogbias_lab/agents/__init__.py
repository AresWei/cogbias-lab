"""Agent implementations."""

from cogbias_lab.agents.base import AgentResponse, BaseAgent
from cogbias_lab.agents.confederate import ConfederateAgent
from cogbias_lab.agents.judge import JudgeAgent
from cogbias_lab.agents.subject import SubjectAgent

__all__ = [
    "AgentResponse",
    "BaseAgent",
    "ConfederateAgent",
    "JudgeAgent",
    "SubjectAgent",
]
