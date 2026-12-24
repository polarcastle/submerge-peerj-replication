from scripts.rev7_pd_compatibility import run


def test_compatibility_router_rejects_every_incompatible_domain():
    result = run()
    assert result["status"] == "pd_compatibility_control_pass"
    assert len(result["cases"]) == 8
    assert {row["case"] for row in result["cases"]} == {
        "exact_same_domain", "wrong_tenant", "wrong_course_scope", "wrong_model",
        "wrong_tokenizer", "wrong_chat_template", "wrong_rope", "wrong_dtype"}
    assert result["cases"][0]["reused_prefix_tokens"] == 4
    assert all(row["mode"] == "FULL_KV" and row["reused_prefix_tokens"] == 0
               for row in result["cases"][1:])
