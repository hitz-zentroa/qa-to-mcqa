from transformers import AutoTokenizer
from langchain_core.prompts import PromptTemplate
from scripts.prompts import PROMPTS

def build_prompt_template(tokenizer, prompt_type: str):
    cfg = PROMPTS[prompt_type]

    chat_format = [
        {"role": "system", "content": cfg["system"]},
        {"role": "user", "content": cfg["user"]},
    ]

    rendered = tokenizer.apply_chat_template(
        chat_format,
        tokenize=False,
        add_generation_prompt=True,
    )

    return PromptTemplate(
        template=rendered,
        input_variables=cfg["variables"],
    )
