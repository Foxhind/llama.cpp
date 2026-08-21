import pytest
from utils import *

server = ServerPreset.tinyllama2()

@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.temperature = 0.0
    server.slot_save_path = "./tmp"


def test_checkpoint_rewind_basic():
    global server
    server.start()

    prompt = "Once upon a time, there was a little girl named Lily who lived in a small village near a dark forest."

    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": 8,
    })
    assert res.status_code == 200
    first_gen = res.body["content"]

    res = server.make_request("POST", "/slots/0?action=checkpoint")
    assert res.status_code == 200
    assert res.body["id_slot"] == 0
    checkpoint_id = res.body["checkpoint_id"]
    n_checkpoint = res.body["n_tokens"]
    assert n_checkpoint > 0

    # append-only continuation of the checkpoint prefix
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt + first_gen + " Then a scary wolf appeared out of nowhere.",
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": 16,
    })
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] == n_checkpoint

    res = server.make_request("POST", "/slots/0?action=rewind", data={
        "checkpoint_id": checkpoint_id,
    })
    assert res.status_code == 200
    assert res.body["id_slot"] == 0
    assert res.body["checkpoint_id"] == checkpoint_id
    assert res.body["n_tokens_after"] == n_checkpoint
    assert res.body["n_tokens_removed"] == res.body["n_tokens_before"] - res.body["n_tokens_after"]

    # the checkpoint is consumed by the rewind
    res = server.make_request("POST", "/slots/0?action=rewind", data={
        "checkpoint_id": checkpoint_id,
    })
    assert res.status_code == 409
    assert match_regex("No active checkpoint", res.body["error"]["message"])

    # a different continuation of the same prefix still works
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt + first_gen + " She smiled and skipped down the path.",
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": 8,
    })
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] == n_checkpoint
    assert res.body["timings"]["prompt_n"] < n_checkpoint


def test_no_full_prefill_after_rewind():
    global server
    server.start()

    prompt = "Once upon a time, there was a little girl named Lily who lived in a small village near a dark forest."

    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": 8,
    })
    assert res.status_code == 200
    first_gen = res.body["content"]

    res = server.make_request("POST", "/slots/0?action=checkpoint")
    assert res.status_code == 200
    checkpoint_id = res.body["checkpoint_id"]
    n_checkpoint = res.body["n_tokens"]

    # speculative request: appends a large branch to the prefix
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt + first_gen + " The wolf was very big and very scary and very hungry and very angry.",
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": 32,
    })
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] == n_checkpoint

    res = server.make_request("POST", "/slots/0?action=rewind", data={
        "checkpoint_id": checkpoint_id,
    })
    assert res.status_code == 200
    assert res.body["n_tokens_after"] == n_checkpoint
    assert res.body["n_tokens_removed"] > 0

    # the next request reuses the whole persistent prefix, only the new suffix is processed
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt + first_gen + " She decided to walk to the village market.",
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": 8,
    })
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] == n_checkpoint
    assert res.body["timings"]["prompt_n"] < 30


def test_clean_run_equivalence():
    global server
    server.start()

    prompt = "Once upon a time, there was a little girl named Lily who lived in a small village near a dark forest."
    suffix = " She decided to walk to the village market."

    # control run: prefix + suffix on a fresh slot
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": 8,
    })
    assert res.status_code == 200
    first_gen = res.body["content"]

    res = server.make_request("POST", "/completion", data={
        "prompt": prompt + first_gen + suffix,
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": 16,
    })
    assert res.status_code == 200
    control_content = res.body["content"]

    # backtracking run: prefix -> checkpoint -> speculative branch -> rewind -> suffix
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "id_slot": 1,
        "cache_prompt": True,
        "n_predict": 8,
    })
    assert res.status_code == 200
    assert res.body["content"] == first_gen

    res = server.make_request("POST", "/slots/1?action=checkpoint")
    assert res.status_code == 200
    checkpoint_id = res.body["checkpoint_id"]

    res = server.make_request("POST", "/completion", data={
        "prompt": prompt + first_gen + " Then a scary wolf appeared out of nowhere and scared everyone.",
        "id_slot": 1,
        "cache_prompt": True,
        "n_predict": 32,
    })
    assert res.status_code == 200
    assert res.body["content"] != control_content

    res = server.make_request("POST", "/slots/1?action=rewind", data={
        "checkpoint_id": checkpoint_id,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/completion", data={
        "prompt": prompt + first_gen + suffix,
        "id_slot": 1,
        "cache_prompt": True,
        "n_predict": 16,
    })
    assert res.status_code == 200
    assert res.body["content"] == control_content


def test_stale_checkpoint_conflict():
    global server
    server.start()

    prompt = "Once upon a time, there was a little girl named Lily who lived in a small village near a dark forest."

    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": 8,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/0?action=checkpoint")
    assert res.status_code == 200
    checkpoint_id = res.body["checkpoint_id"]

    # modify the slot prefix in a non-append-only way
    res = server.make_request("POST", "/completion", data={
        "prompt": "The quick brown fox jumps over the lazy dog.",
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": 4,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/0?action=rewind", data={
        "checkpoint_id": checkpoint_id,
    })
    assert res.status_code == 409
    assert match_regex("no longer matches", res.body["error"]["message"])

    # the stale checkpoint is removed, so a new checkpoint can be created
    res = server.make_request("POST", "/slots/0?action=checkpoint")
    assert res.status_code == 200


def test_truncated_prefix_invalidates_checkpoint():
    global server
    server.start()

    prompt = "Once upon a time, there was a little girl named Lily who lived in a small village near a dark forest."

    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": 8,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/0?action=checkpoint")
    assert res.status_code == 200
    checkpoint_id = res.body["checkpoint_id"]

    # shrink the slot below the checkpoint position
    res = server.make_request("POST", "/completion", data={
        "prompt": "Once upon a time",
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": 2,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/0?action=rewind", data={
        "checkpoint_id": checkpoint_id,
    })
    assert res.status_code == 409
    assert match_regex("no longer matches", res.body["error"]["message"])

    # the stale checkpoint is removed, so a new checkpoint can be created
    res = server.make_request("POST", "/slots/0?action=checkpoint")
    assert res.status_code == 200


def test_erase_invalidates_checkpoint():
    global server
    server.start()

    prompt = "Once upon a time, there was a little girl named Lily who lived in a small village near a dark forest."

    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": 8,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/0?action=checkpoint")
    assert res.status_code == 200
    checkpoint_id = res.body["checkpoint_id"]

    res = server.make_request("POST", "/slots/0?action=erase")
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/0?action=rewind", data={
        "checkpoint_id": checkpoint_id,
    })
    assert res.status_code == 409
    assert match_regex("No active checkpoint", res.body["error"]["message"])


def test_wrong_checkpoint_id():
    global server
    server.start()

    prompt = "Once upon a time, there was a little girl named Lily who lived in a small village near a dark forest."

    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": 8,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/0?action=checkpoint")
    assert res.status_code == 200
    checkpoint_id = res.body["checkpoint_id"]

    res = server.make_request("POST", "/slots/0?action=rewind", data={
        "checkpoint_id": checkpoint_id + 12345,
    })
    assert res.status_code == 409
    assert match_regex("No active checkpoint", res.body["error"]["message"])


def test_wrong_slot():
    global server
    server.start()

    prompt = "Once upon a time, there was a little girl named Lily who lived in a small village near a dark forest."

    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": 8,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/0?action=checkpoint")
    assert res.status_code == 200
    checkpoint_id = res.body["checkpoint_id"]

    # a checkpoint of another slot cannot be applied here
    res = server.make_request("POST", "/slots/1?action=rewind", data={
        "checkpoint_id": checkpoint_id,
    })
    assert res.status_code == 409
    assert match_regex("No active checkpoint", res.body["error"]["message"])


def test_checkpoint_already_exists():
    global server
    server.start()

    prompt = "Once upon a time, there was a little girl named Lily who lived in a small village near a dark forest."

    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": 8,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/0?action=checkpoint")
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/0?action=checkpoint")
    assert res.status_code == 409
    assert match_regex("already exists", res.body["error"]["message"])


def test_busy_slot():
    global server
    server.start()

    # force a long generation by constraining the output to letters only
    grammar = "root ::= [a-z]+"

    stream = server.make_stream_request("POST", "/completion", data={
        "prompt": "Once upon a time, there was a little girl named Lily who lived in a small village near a dark forest.",
        "id_slot": 0,
        "cache_prompt": True,
        "stream": True,
        "n_predict": 384,
        "grammar": grammar,
    })

    # wait until the first chunk is sent, the slot is now busy
    next(stream)

    res = server.make_request("POST", "/slots/0?action=checkpoint")
    assert res.status_code == 409
    assert match_regex("busy", res.body["error"]["message"])

    res = server.make_request("POST", "/slots/0?action=rewind", data={
        "checkpoint_id": 1,
    })
    assert res.status_code == 409
    assert match_regex("busy", res.body["error"]["message"])

    # drain the stream so the slot is released
    for _ in stream:
        pass

    # the slot is idle again, checkpoint now succeeds
    res = server.make_request("POST", "/slots/0?action=checkpoint")
    assert res.status_code == 200


def test_context_shift_invalidates_checkpoint():
    global server
    server.enable_ctx_shift = True
    server.start()

    prompt = "Hi how are you"

    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": 4,
    })
    assert res.status_code == 200
    first_gen = res.body["content"]

    res = server.make_request("POST", "/slots/0?action=checkpoint")
    assert res.status_code == 200
    checkpoint_id = res.body["checkpoint_id"]

    # generate until the context is full, forcing a context shift
    # the shift removes part of the checkpoint prefix, so the checkpoint becomes invalid
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt + first_gen,
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": 384,
        "grammar": "root ::= [a-z]+",
    })
    assert res.status_code == 200
    assert res.body["truncated"] is True

    res = server.make_request("POST", "/slots/0?action=rewind", data={
        "checkpoint_id": checkpoint_id,
    })
    assert res.status_code == 409
    assert match_regex("No active checkpoint", res.body["error"]["message"])
