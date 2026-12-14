import pytest

from langchain_core.prompts import ChatPromptTemplate

from src.core.exceptions import NotFoundError
from src.core.paths import paths
from src.core.prompts.loader import load_prompt


def test_get_prompt_no_prompt_found_returns_not_found_error(mocker, tmp_path):
    mocker.patch.object(paths.data, "prompts", tmp_path)

    prompt_name = "definitely_not_existing_prompt_xyz.csv"

    with pytest.raises(NotFoundError) as error:
        load_prompt(prompt_name)

    assert error.value.status_code == 404
    assert error.value.detail == f"Prompt not found: {prompt_name}"
    assert error.value.code == "PROMPT_NOT_FOUND"


def test_load_prompt_returns_chat_prompt_template(mocker, tmp_path):
    mocker.patch.object(paths.data, "prompts", tmp_path)

    (tmp_path / "test_prompt.yaml").write_text(
        """
        messages:
          - role: human
            content: 
              'hello {name}'
        """,
        encoding="utf-8",
    )
    prompt = load_prompt("test_prompt")
    assert isinstance(prompt, ChatPromptTemplate)
    messages = prompt.format_messages(name="world")
    assert messages[0].content == "hello world"
