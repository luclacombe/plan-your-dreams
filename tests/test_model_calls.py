"""Model calls and task cards, against a fake OpenRouter: records, money, retries, caching and the host protocol."""

from __future__ import annotations

import json
import threading

import pytest

from plan_your_dreams import spec
from plan_your_dreams.core import openrouter, tasks
from plan_your_dreams.core.runfolder import BudgetExceeded, Run, read_json, write_json

ANSWER = {
    "type": "object",
    "properties": {"rooms": {"type": "integer"}},
    "required": ["rooms"],
    "additionalProperties": False,
}


def card(**kw: object) -> dict:
    return {
        "id": "count",
        "role": "plan_text",
        "stage": "plan",
        "prompt": "How many rooms?",
        "output_schema": ANSWER,
        "output": "work/count.json",
        **kw,
    }


# ---- openrouter ----------------------------------------------------------------------------------------------------
def test_chat_writes_a_call_record_and_ledger_line(run: Run, fake) -> None:
    fake.replies = ['{"rooms": 4}']
    reply = openrouter.chat(run, "plan_text", "count", schema=ANSWER, stage="plan", ref="count")
    rec = spec.load(run.path("calls", f"{reply.call_id}.json"), "call")
    assert rec["reply_text"] == '{"rooms": 4}' and rec["usd"] == 0.001 and rec["served"] == "google/gemini-4-argon"
    assert rec["params"]["temperature"] == 0.0 and rec["params"]["response_format"]["type"] == "json_schema"
    assert fake.requests[0]["provider"] == {"require_parameters": True}
    assert run.spent() == pytest.approx(0.001)


def test_anthropic_roles_send_no_temperature(run: Run, fake) -> None:
    fake.replies = ["ok"]
    openrouter.chat(run, "designer", "hi")
    assert "temperature" not in fake.requests[0]


def test_structured_output_falls_back_when_unsupported(run: Run, fake) -> None:
    fake.replies = [openrouter.ProviderError("OpenRouter 400: response_format not supported"), '{"rooms": 2}']
    reply = openrouter.chat(run, "plan_text", "count", schema=ANSWER)
    assert openrouter.parse_json(reply.text) == {"rooms": 2}
    assert "response_format" not in fake.requests[1]
    assert len(list(run.path("calls").glob("*.json"))) == 2  # the refused call is recorded too, at no cost
    assert run.spent() == pytest.approx(0.001)


def test_cut_off_reply_is_a_bad_reply(run: Run, fake) -> None:
    fake.replies = ["<cut>"]
    with pytest.raises(openrouter.BadReply):
        openrouter.chat(run, "plan_text", "count")


def test_budget_is_checked_before_the_call(run: Run, fake) -> None:
    info = run.info
    info["budget_usd"] = 0.01  # less than one plan_text estimate
    write_json(run.path("run.json"), info)
    with pytest.raises(BudgetExceeded):
        openrouter.chat(run, "plan_text", "count")
    assert fake.requests == []


def test_parallel_reservations_cannot_overshoot(run: Run) -> None:
    info = run.info
    info["budget_usd"] = 0.10
    write_json(run.path("run.json"), info)
    ok, refused = [], []

    def reserve() -> None:
        try:
            run.reserve(0.03)
            ok.append(1)
        except BudgetExceeded:
            refused.append(1)

    threads = [threading.Thread(target=reserve) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(ok) == 3 and len(refused) == 7


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ('{"a": 1}', {"a": 1}),
        ('```json\n{"a": 1}\n```', {"a": 1}),
        ('thinking... {"a": "x \\" }"} then {"b": {"c": 1}}', {"b": {"c": 1}}),
    ],
)
def test_parse_json(text: str, want: dict) -> None:
    assert openrouter.parse_json(text) == want


def test_parse_json_never_returns_a_fragment_of_a_cut_off_answer() -> None:
    with pytest.raises(openrouter.BadReply):
        openrouter.parse_json('{"problems": [{"severity": "major"}, {"severity": "mi')


# ---- task cards ----------------------------------------------------------------------------------------------------
def test_answer_is_cached_until_an_input_changes(run: Run, fake) -> None:
    fake.replies = ['{"rooms": 4}']
    assert tasks.run_task(run, card()) == {"rooms": 4}
    assert tasks.run_task(run, card()) == {"rooms": 4}
    assert len(fake.requests) == 1
    fake.replies = ['{"rooms": 5}']
    assert tasks.run_task(run, card(prompt="How many rooms, counting the balcony?")) == {"rooms": 5}
    assert len(fake.requests) == 2


def test_input_file_contents_are_part_of_the_cache_key(run: Run, fake) -> None:
    c = card(inputs=[{"path": "plan.json"}])
    fake.replies = ['{"rooms": 4}', '{"rooms": 6}']
    tasks.run_task(run, c)
    plan = read_json(run.path("plan.json"))
    plan["x_note"] = "changed"
    write_json(run.path("plan.json"), plan)
    assert tasks.run_task(run, c) == {"rooms": 6}


def test_rejected_answer_goes_back_with_its_reasons(run: Run, fake) -> None:
    fake.replies = ['{"rooms": -1}', '{"rooms": 4}']
    check = lambda c, a: [] if a["rooms"] > 0 else ["rooms must be positive"]
    assert tasks.run_task(run, card(), check=check) == {"rooms": 4}
    assert "rooms must be positive" in fake.last_text() and '"rooms": -1' in fake.last_text()
    saved = read_json(run.path("tasks", "count.json"))
    assert saved["status"] == "done" and saved["attempts"] == 2 and len(saved["answered_by"]["calls"]) == 2


def test_unparseable_reply_is_retried(run: Run, fake) -> None:
    fake.replies = ["I think there are four.", '{"rooms": 4}']
    assert tasks.run_task(run, card()) == {"rooms": 4}


def test_card_fails_after_max_attempts(run: Run, fake) -> None:
    fake.replies = ['{"rooms": "four"}'] * 3
    with pytest.raises(tasks.TaskFailed):
        tasks.run_task(run, card())
    assert read_json(run.path("tasks", "count.json"))["status"] == "failed"


def test_a_failed_call_leaves_a_good_cached_card_and_its_answer_intact(run: Run, fake) -> None:
    fake.replies = ['{"rooms": 4}']
    tasks.run_task(run, card())
    path = run.path("tasks", "count.json")
    card_before, answer_before = path.read_bytes(), run.path("work", "count.json").read_bytes()
    # the same card asked again with a changed input (another prompt, as another executor would): it fails
    fake.replies = ['{"rooms": "four"}'] * 3
    with pytest.raises(tasks.TaskFailed):
        tasks.run_task(run, card(prompt="How many rooms, counting the balcony?"))
    assert path.read_bytes() == card_before and run.path("work", "count.json").read_bytes() == answer_before
    assert read_json(run.path("tasks", "count.failed"))["status"] == "failed"  # the failure is still on record
    # an unparseable reply that exhausts its attempts too
    fake.replies = ["<cut>"] * 3
    with pytest.raises(tasks.TaskFailed):
        tasks.run_task(run, card(prompt="and the hall?"))
    assert path.read_bytes() == card_before
    # the old question is still answered from the cache, with no call
    n = len(fake.requests)
    assert tasks.run_task(run, card()) == {"rooms": 4} and len(fake.requests) == n
    assert read_json(path)["status"] == "done"


def test_a_failed_card_with_no_good_answer_is_still_recorded(run: Run, fake) -> None:
    fake.replies = ['{"rooms": "four"}'] * 3
    with pytest.raises(tasks.TaskFailed):
        tasks.run_task(run, card())
    assert read_json(run.path("tasks", "count.json"))["status"] == "failed"
    assert not run.path("tasks", "count.failed").exists()


def test_errors_retrying_cannot_fix_are_raised_at_once(run: Run, fake) -> None:
    fake.replies = [openrouter.CreditError("OpenRouter 402: out of credit")]
    with pytest.raises(openrouter.CreditError):
        tasks.run_task(run, card())
    assert len(fake.requests) == 1


def test_cached_answer_that_fails_a_new_check_is_asked_again(run: Run, fake) -> None:
    fake.replies = ['{"rooms": 4}', '{"rooms": 5}']
    tasks.run_task(run, card())
    assert tasks.run_task(run, card(), check=lambda c, a: [] if a["rooms"] == 5 else ["expected 5"]) == {"rooms": 5}
    assert list(run.path("work").glob("count.rejected*.json"))


def test_host_answers_unmeasured_roles_in_one_batch(run: Run, fake) -> None:
    info = run.info
    info["executor"] = "host"
    write_json(run.path("run.json"), info)
    style = {**card(id="style", role="designer", output="work/style.json")}
    furnish = {**card(id="furnish", role="designer", output="work/furnish.json")}
    with pytest.raises(tasks.TaskPending) as e:
        tasks.run_tasks(run, [style, furnish])
    assert e.value.cards == ["style", "furnish"] and fake.requests == []
    # the host answers; a bad answer is refused by `done`
    write_json(run.path("work", "style.json"), {"rooms": "many"})
    assert tasks.done(run, "style")
    for c in ("style", "furnish"):
        write_json(run.path("work", f"{c}.json"), {"rooms": 3})
        assert tasks.done(run, c) == []
    assert tasks.run_tasks(run, [style, furnish]) == [{"rooms": 3}, {"rooms": 3}]
    assert read_json(run.path("tasks", "style.json"))["answered_by"]["executor"] == "host"


def test_measured_roles_never_go_to_the_host(run: Run, fake) -> None:
    info = run.info
    info["executor"] = "host"
    write_json(run.path("run.json"), info)
    fake.replies = ['{"rooms": 4}']
    assert tasks.run_task(run, card()) == {"rooms": 4}  # plan_text is measured: OpenRouter answers


def test_the_host_cannot_answer_a_measured_card_or_a_run_that_is_not_its_own(run: Run, fake) -> None:
    fake.replies = ['{"rooms": 1}'] * 3
    with pytest.raises(tasks.TaskFailed):  # three answers the check refuses: the card failed
        tasks.run_task(run, card(), check=lambda c, a: ["no"])
    write_json(run.path("work", "count.json"), {"rooms": 9})  # the host writes an answer anyway
    assert "executor is openrouter" in tasks.done(run, "count")[0]
    info = run.info
    info["executor"] = "host"
    write_json(run.path("run.json"), info)
    assert "measured" in tasks.done(run, "count")[0]  # plan_text is a measured role
    assert read_json(run.path("tasks", "count.json"))["status"] == "failed"
    fake.replies = ['{"rooms": 4}']
    assert tasks.run_task(run, card()) == {"rooms": 4}  # the rerun asks the pinned model, not the host's file
    assert read_json(run.path("tasks", "count.json"))["answered_by"]["executor"] == "openrouter"


def test_only_a_waiting_card_can_be_answered_by_the_host(run: Run, fake) -> None:
    info = run.info
    info["executor"] = "host"
    write_json(run.path("run.json"), info)
    with pytest.raises(tasks.TaskPending):
        tasks.run_task(run, card(role="designer"))
    write_json(run.path("work", "count.json"), {"rooms": 3})
    assert tasks.done(run, "count") == []
    assert "not waiting" in tasks.done(run, "count")[0]  # answered already


def test_a_cached_host_answer_is_ignored_for_a_measured_role(run: Run, fake) -> None:
    fake.replies = ['{"rooms": 4}', '{"rooms": 5}']
    tasks.run_task(run, card())
    path = run.path("tasks", "count.json")
    forged = read_json(path)
    forged["answered_by"] = {"executor": "host", "model": "host", "calls": []}
    write_json(path, forged)
    write_json(run.path("work", "count.json"), {"rooms": 9})
    assert tasks.run_task(run, card()) == {"rooms": 5}  # asked again: a measured card's cache is the model's
    assert len(fake.requests) == 2


def test_workers_answer_in_parallel_and_keep_order(run: Run, fake) -> None:
    fake.replies = [
        lambda body: json.dumps({"rooms": int(body["messages"][-1]["content"][-1]["text"].split("#")[1].split()[0])})
    ] * 6
    cards = [card(id=f"c{i}", prompt=f"card #{i} of six", output=f"work/c{i}.json") for i in range(6)]
    assert tasks.run_tasks(run, cards, workers=3) == [{"rooms": i} for i in range(6)]


def test_check_sees_its_card(run: Run, fake) -> None:
    fake.replies = ['{"rooms": 1}', '{"rooms": 2}']
    want = {"a": 1, "b": 2}
    check = lambda c, a: [] if a["rooms"] == want[c["id"]] else [f"{c['id']} wants {want[c['id']]}"]
    cards = [card(id=k, prompt=f"card {k}", output=f"work/{k}.json") for k in want]
    assert tasks.run_tasks(run, cards, check=check) == [{"rooms": 1}, {"rooms": 2}]
