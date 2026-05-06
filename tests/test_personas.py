"""Tests for the persona generator."""

from pathlib import Path

from cogbias_lab.personas.generator import PersonaGenerator


def test_generator_is_deterministic():
    pg1 = PersonaGenerator(seed=42)
    pg2 = PersonaGenerator(seed=42)
    a = pg1.generate(5)
    b = pg2.generate(5)
    assert [p.persona_id for p in a] == [p.persona_id for p in b]
    assert [p.name for p in a] == [p.name for p in b]


def test_different_seeds_produce_different_personas():
    a = PersonaGenerator(seed=1).generate(5)
    b = PersonaGenerator(seed=2).generate(5)
    # At minimum, one persona id should differ
    assert {p.persona_id for p in a} != {p.persona_id for p in b}


def test_persona_traits_in_unit_range():
    personas = PersonaGenerator(seed=7).generate(50)
    for p in personas:
        for trait in (
            p.need_for_cognition,
            p.conformity_disposition,
            p.risk_aversion,
            p.authority_trust,
        ):
            assert 0.0 <= trait <= 1.0


def test_system_prompt_includes_key_fields():
    p = PersonaGenerator(seed=0).generate(1)[0]
    sp = p.system_prompt()
    assert p.name in sp
    assert p.occupation in sp
    assert p.cultural_background in sp
    # Should reference at least one cognitive dimension
    assert "cognition" in sp.lower()


def test_save_and_load_round_trip(tmp_path: Path):
    pg = PersonaGenerator(seed=0)
    original = pg.generate(3)
    out = tmp_path / "personas.json"
    pg.save(original, out)
    reloaded = pg.load(out)
    assert original == reloaded
