import pytest

from src.core.paths import paths


@pytest.fixture
def prompt_file(tmp_path, mocker):
    mocker.patch.object(paths.data, "prompts", tmp_path)
    prompt_name = "test_prompt.yaml"
    (tmp_path / prompt_name).write_text(
        """
        input_variables:
          - context
          - question
        messages:
          - role: human
            content: |
              context: {context}
              question: {question}
        """,
        encoding="utf-8",
    )
    return prompt_name
