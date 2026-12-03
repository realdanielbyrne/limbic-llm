"""Offline tiny models for the round-15 tests and server smoke runs (no downloads).

``tiny_tokenizer()`` is a byte-level ``PreTrainedTokenizerFast`` (256 byte tokens, no merges) with the Qwen chat
specials (``<|endoftext|>`` 256 = pad/eos, ``<|im_start|>`` 257, ``<|im_end|>`` 258) and a ChatML template with the
``enable_thinking`` switch, so chat rendering, stop ids and the thinking-off convention are exercised as on Qwen.
``tiny_model("qwen3")`` is a random float32 Qwen3 of width 64 (4 blocks) with a 512-token vocabulary.
"""

from __future__ import annotations

import torch

CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}{% endif %}")


def tiny_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    vocab = {c: i for i, c in enumerate(sorted(alphabet))}
    tk = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tk.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|endoftext|>", pad_token="<|endoftext|>",
                                  additional_special_tokens=["<|im_start|>", "<|im_end|>"])
    tok.chat_template = CHAT_TEMPLATE
    assert tok.convert_tokens_to_ids("<|endoftext|>") == 256
    return tok


def tiny_model(arch: str = "qwen3", seed: int = 0):
    import transformers
    torch.manual_seed(seed)
    if arch == "qwen3":
        cfg = transformers.Qwen3Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                                       num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                                       max_position_embeddings=2048, bos_token_id=256, eos_token_id=258,
                                       pad_token_id=256, tie_word_embeddings=True)
        model = transformers.AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
    else:
        raise ValueError(arch)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
