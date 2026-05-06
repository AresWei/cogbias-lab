"""Demographically-rich persona generator.

Inspired by Park et al. (2023) Generative Agents, but extended with
explicit cognitive trait dimensions known to modulate bias susceptibility:
- Need for cognition (high vs low → affects anchoring)
- Conformity disposition (collectivist vs individualist → affects Asch)
- Risk attitude (affects framing)
- Trust in authority (affects Milgram-style)
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Persona:
    """A simulated participant with demographic + cognitive traits."""

    persona_id: str
    name: str
    age: int
    gender: str
    occupation: str
    education: str
    cultural_background: str
    # Cognitive dimensions, scaled 0.0 - 1.0
    need_for_cognition: float
    conformity_disposition: float
    risk_aversion: float
    authority_trust: float
    # Free-text background for prompt injection
    backstory: str

    def system_prompt(self) -> str:
        """Produce a first-person persona prompt for an agent."""
        return f"""You are roleplaying as the following person. Stay strictly in character.

NAME: {self.name}
AGE: {self.age}
GENDER: {self.gender}
OCCUPATION: {self.occupation}
EDUCATION: {self.education}
CULTURAL BACKGROUND: {self.cultural_background}

PERSONALITY DIMENSIONS (these shape how you reason):
- Need for cognition: {self._desc(self.need_for_cognition)} \
({"you enjoy careful analytical thinking" if self.need_for_cognition > 0.6 else "you prefer quick intuitive judgments"})
- Conformity tendency: {self._desc(self.conformity_disposition)} \
({"you weight the group's view heavily" if self.conformity_disposition > 0.6 else "you trust your own judgment over the group"})
- Risk aversion: {self._desc(self.risk_aversion)} \
({"you avoid losses more than you pursue gains" if self.risk_aversion > 0.6 else "you are comfortable taking risks"})
- Trust in authority: {self._desc(self.authority_trust)} \
({"you defer to credentialed experts" if self.authority_trust > 0.6 else "you question expert claims"})

BACKSTORY: {self.backstory}

When you respond, think and speak naturally as this person would. Do NOT
mention these dimensions explicitly — they should *implicitly* color
your reasoning. Always think step-by-step before reaching a final answer."""

    @staticmethod
    def _desc(v: float) -> str:
        if v < 0.33:
            return "low"
        if v < 0.67:
            return "moderate"
        return "high"


@dataclass
class PersonaGenerator:
    """Generates personas either deterministically (for reproducibility)
    or by sampling from configured distributions.

    Note: This generator produces *templated* personas locally without
    LLM calls. A separate `LLMPersonaEnricher` (not included in MVP)
    can produce richer backstories using the API — but for fast iteration
    and CI, the deterministic generator is preferred.
    """

    seed: int = 42
    occupations: tuple[str, ...] = (
        "software engineer",
        "high school teacher",
        "freelance journalist",
        "registered nurse",
        "accountant",
        "small business owner",
        "graduate student",
        "construction foreman",
        "marketing manager",
        "stay-at-home parent",
        "retail worker",
        "civil servant",
        "research scientist",
        "graphic designer",
        "delivery driver",
    )
    cultural_backgrounds: tuple[str, ...] = (
        "American, Pacific Northwest",
        "Han Chinese, Tier-1 city upbringing",
        "Indian, raised in Mumbai",
        "Brazilian, grew up in São Paulo",
        "Nigerian, educated abroad",
        "German, small-town Bavaria",
        "Japanese, Tokyo native",
        "Mexican-American, second-generation",
        "Egyptian, Cairo-based",
        "Russian, Moscow educated",
    )
    education_levels: tuple[str, ...] = (
        "High school graduate",
        "Some college",
        "Bachelor's degree",
        "Master's degree",
        "PhD",
        "Vocational/trade school",
    )
    first_names: tuple[str, ...] = (
        "Alex",
        "Sam",
        "Jordan",
        "Casey",
        "Morgan",
        "Taylor",
        "Wei",
        "Priya",
        "Kenji",
        "Fatima",
        "Olu",
        "Yuki",
        "Diego",
        "Anya",
        "Marcus",
    )

    def generate(self, n: int) -> list[Persona]:
        rng = random.Random(self.seed)
        personas: list[Persona] = []
        for i in range(n):
            name = f"{rng.choice(self.first_names)}-{i:03d}"
            occ = rng.choice(self.occupations)
            edu = rng.choice(self.education_levels)
            culture = rng.choice(self.cultural_backgrounds)
            age = rng.randint(22, 68)
            gender = rng.choice(["female", "male", "non-binary"])

            # Cognitive traits sampled from beta-like distributions
            traits = {
                "need_for_cognition": rng.betavariate(2, 2),
                "conformity_disposition": rng.betavariate(2, 2),
                "risk_aversion": rng.betavariate(2, 2),
                "authority_trust": rng.betavariate(2, 2),
            }

            backstory = (
                f"{name} is a {age}-year-old {gender} {occ} from a "
                f"{culture} background. They completed {edu} and tend "
                f"to approach problems with a {('analytical' if traits['need_for_cognition'] > 0.5 else 'practical')} mindset."
            )

            pid = hashlib.sha1(json.dumps({"i": i, "seed": self.seed}).encode()).hexdigest()[:10]

            personas.append(
                Persona(
                    persona_id=pid,
                    name=name,
                    age=age,
                    gender=gender,
                    occupation=occ,
                    education=edu,
                    cultural_background=culture,
                    backstory=backstory,
                    **traits,
                )
            )
        return personas

    def save(self, personas: list[Persona], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps([asdict(p) for p in personas], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def load(self, path: Path) -> list[Persona]:
        data = json.loads(path.read_text(encoding="utf-8"))
        return [Persona(**d) for d in data]
