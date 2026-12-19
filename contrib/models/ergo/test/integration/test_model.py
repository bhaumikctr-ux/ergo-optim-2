# SPDX-License-Identifier: Apache-2.0
"""Integration test for Amazon Ergo, served through vLLM on Neuron (one trn2.48xlarge).

Serves the real checkpoint with the configuration from the README (TP=64, DCP=8, LNC=2, 512K context) and checks
short answers, a few GSM8K questions with reasoning off and on, a passkey in a ~30K-token prompt, and greedy
determinism.

Install the package so that the TP worker processes see the model too:

    pip install -e contrib/models/ergo
    ERGO_MODEL_PATH=/path/to/Ergo ERGO_TOKENIZER_PATH=/path/to/ergo-tok NEURON_SKIP_EFA_AFFINITY=1 \
        pytest contrib/models/ergo/test/integration/test_model.py -v -s --timeout=10800

Starting the engine compiles the graphs (about 47 minutes with an empty compile cache, see the README).
"""

import glob
import os
import re

import pytest

MODEL_PATH = os.environ.get("ERGO_MODEL_PATH")
TOKENIZER_PATH = os.environ.get("ERGO_TOKENIZER_PATH", MODEL_PATH)

pytestmark = [
    pytest.mark.skipif(not glob.glob("/dev/neuron*"), reason="needs Neuron devices (trn2.48xlarge)"),
    pytest.mark.skipif(not MODEL_PATH, reason="set ERGO_MODEL_PATH to the Amazon-FMR/Ergo checkpoint"),
]

# From the GSM8K test set (github.com/openai/grade-school-math, MIT license): question, answer.
GSM8K = [
    (
        "Janet’s ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her "
        "friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. "
        "How much in dollars does she make every day at the farmers' market?",
        "18",
    ),
    ("A robe takes 2 bolts of blue fiber and half that much white fiber.  How many bolts in total does it take?", "3"),
    (
        "James decides to run 3 sprints 3 times a week.  He runs 60 meters each sprint.  How many total meters does "
        "he run a week?",
        "540",
    ),
    (
        "Kylar went to the store to buy glasses for his new apartment. One glass costs $5, but every second glass "
        "costs only 60% of the price. Kylar wants to buy 16 glasses. How much does he need to pay for them?",
        "64",
    ),
    (
        "Toulouse has twice as many sheep as Charleston. Charleston has 4 times as many sheep as Seattle. How many "
        "sheep do Toulouse, Charleston, and Seattle have together if Seattle has 20 sheep?",
        "260",
    ),
]
GSM8K_INSTRUCTION = "Solve the problem. Write the final answer as a number on the last line, in the form: #### <number>"


@pytest.fixture(scope="module")
def llm():
    from vllm import LLM

    return LLM(
        model=MODEL_PATH,
        tokenizer=TOKENIZER_PATH,
        tensor_parallel_size=64,
        decode_context_parallel_size=8,
        max_model_len=524288,
        max_num_seqs=32,
        max_num_batched_tokens=2048,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        kv_cache_dtype="auto",
        gpu_memory_utilization=0.86,
        additional_config={
            "neuron_config": {
                "on_device_sampling_config": {},
                "num_batched_tokens_buckets": [2048],
                "kv_segment_size_buckets": [2048],
                "num_seqs_buckets": [1, 8, 16, 32],
                "decode_context_length_buckets": [65536, 262144],
                "kv_cache_overcommit": True,
            }
        },
    )


def chat(llm, prompts, max_tokens=64, think=False):
    from vllm import SamplingParams

    outs = llm.chat(
        [[{"role": "user", "content": p}] for p in prompts],
        SamplingParams(temperature=0.0, max_tokens=max_tokens),
        chat_template_kwargs={"enable_thinking": think},
    )
    texts = [o.outputs[0].text.strip() for o in outs]
    for p, t in zip(prompts, texts):
        print(f"Q: {p[:80]!r} -> {t[-200:]!r}")
    return texts


def final_number(text):
    m = re.findall(r"####\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    return m[-1].replace(",", "") if m else None


def test_short_answers(llm):
    capital, product = chat(
        llm,
        [
            "What is the capital of France? Answer in one word.",
            "What is 7 times 8? Answer with the number only.",
        ],
    )
    assert "paris" in capital.lower()
    assert "56" in product


def test_gsm8k_reasoning_off(llm):
    texts = chat(llm, [f"{q}\n\n{GSM8K_INSTRUCTION}" for q, _ in GSM8K], max_tokens=512)
    assert [final_number(t) for t in texts] == [a for _, a in GSM8K]


def test_gsm8k_reasoning_on(llm):
    texts = chat(llm, [f"{q}\n\n{GSM8K_INSTRUCTION}" for q, _ in GSM8K[:2]], max_tokens=4096, think=True)
    assert [final_number(t) for t in texts] == [a for _, a in GSM8K[:2]]


def test_passkey_in_a_long_prompt(llm):
    # ~30K tokens: 15 prefill chunks, far past the 512-token sliding window, so the global layers must find it.
    filler = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
    prompt = (
        filler * 900
        + "The pass key is 72913. Remember it. 72913 is the pass key. "
        + filler * 900
        + "What is the pass key? Answer with the number only."
    )
    (answer,) = chat(llm, [prompt], max_tokens=16)
    assert "72913" in answer


def test_greedy_is_deterministic(llm):
    prompt = "List three primary colors, comma separated."
    assert chat(llm, [prompt]) == chat(llm, [prompt])
