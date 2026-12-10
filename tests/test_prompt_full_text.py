"""What the deep check and the summary prompt get in their full-text slot: the paper's text, or, when only the
abstract could be read, a note saying so (not the abstract labeled as the full paper)."""
from unittest.mock import patch

from app import crawl, prompts

ABSTRACT = "We study things."
TEXT = "Introduction. " + "Body sentence. " * 200


def _prompt_of(fn, *args, **kw):
    with patch.object(crawl, "_llm_json", return_value=({}, "m", 1, {})) as llm:
        fn(*args, **kw)
    return llm.call_args.args[0][0]["content"]


def test_deep_check_says_when_there_is_no_full_text():
    deep = lambda content: _prompt_of(crawl._screen_paper_deep, "T", ABSTRACT, content, "interest", [])
    assert TEXT in deep(TEXT) and prompts.NO_FULL_TEXT not in deep(TEXT)
    assert prompts.NO_FULL_TEXT in deep(ABSTRACT)  # callers pass the abstract when no text was found
    assert "Full paper text (references left out):" in deep(TEXT)


def test_summary_says_when_there_is_no_full_text():
    summ = lambda content: _prompt_of(crawl.generate_summary_with_full_content, "T", ABSTRACT, content)
    assert TEXT in summ(TEXT) and prompts.NO_FULL_TEXT not in summ(TEXT)
    assert prompts.NO_FULL_TEXT in summ("") and prompts.NO_FULL_TEXT in summ(ABSTRACT)
