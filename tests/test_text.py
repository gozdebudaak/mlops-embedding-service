from embedding_service.text import build_text


def test_combines_name_and_description():
    assert build_text("Strap top", "Jersey top with narrow straps.") == (
        "Strap top. Jersey top with narrow straps."
    )


def test_collapses_whitespace():
    assert build_text("  Strap   top ", "Jersey\n top") == "Strap top. Jersey top"


def test_handles_missing_parts():
    assert build_text("Strap top", None) == "Strap top"
    assert build_text(None, "Jersey top") == "Jersey top"
    assert build_text(None, None) == ""


def test_is_deterministic():
    assert build_text("A", "B") == build_text("A", "B")
