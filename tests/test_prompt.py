from daleel.generation.prompt import REFUSAL, SYSTEM, build_messages, citation, label


def article(aid: str, number: int, bis: bool = False, text: str = "") -> dict:
    return {"article_id": aid, "number": number, "bis": bis, "text": text, "status": "in_force"}


def test_labels_follow_number_and_bis() -> None:
    assert label(article("art-053", 53)) == "المادة 53"
    assert citation(article("art-011-bis", 11, bis=True)) == "[المادة 11 مكرر]"


def test_system_prompt_ends_with_the_exact_refusal() -> None:
    assert SYSTEM.endswith("\n" + REFUSAL)
    assert "[المادة 11 مكرر]" in SYSTEM


def test_user_message_heads_each_article_with_its_citation_in_rank_order() -> None:
    articles = [
        article("art-079-bis", 79, bis=True, text="نص المكرر"),
        article("art-053", 53, text="نص التجربة"),
    ]
    messages = build_messages("ما مدة التجربة؟", articles)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == SYSTEM
    assert messages[1]["content"] == (
        "المواد:\n\n[المادة 79 مكرر]\nنص المكرر\n\n[المادة 53]\nنص التجربة\n\n"
        "السؤال: ما مدة التجربة؟"
    )
