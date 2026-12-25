import sys
from types import ModuleType

import pytest

pytest.importorskip("chz")
pytest.importorskip("datasets")
pytest.importorskip("tinker_cookbook")

from recipes.rl_quickstart.math_grpo import task as math_task  # noqa: E402
from recipes.rl_quickstart.math_grpo import train as math_train  # noqa: E402

PREFIX = [
    {"role": "user", "content": "What is 1+1?"},
    {"role": "assistant", "content": "\\boxed{2}"},
]
SUFFIX = " Answer in \\boxed{}."


def _boxed(text: str) -> str:
    if not text.startswith("\\boxed{"):
        raise ValueError(text)
    return text[len("\\boxed{") : -1]


class _Rows(list):
    """Dict rows with the ``Dataset.shuffle`` call the loaders make."""

    def __init__(self, rows, shuffles):
        super().__init__(rows)
        self.shuffles = shuffles

    def shuffle(self, seed):
        self.shuffles.append(seed)
        return _Rows(reversed(self), self.shuffles)


@pytest.fixture
def fake_cookbook(monkeypatch):
    """Offline stand-ins for math_env, math_grading and ``load_dataset``."""
    calls = {"load_dataset": [], "shuffles": []}

    class MathEnv:
        @staticmethod
        def standard_fewshot_prefix():
            return list(PREFIX)

        @classmethod
        def question_suffix(cls):
            return SUFFIX

    env = ModuleType("tinker_cookbook.recipes.math_rl.math_env")
    env.MathEnv = MathEnv
    env._get_hendrycks_math_train = lambda: _Rows(
        [
            {"problem": "train 1", "solution": "\\boxed{1}"},
            {"problem": "train 2", "solution": "\\boxed{2}"},
        ],
        calls["shuffles"],
    )
    env._get_hendrycks_math_test = lambda: [
        {"problem": "test 1", "solution": "\\boxed{5}"}
    ]
    grading = ModuleType("tinker_cookbook.recipes.math_rl.math_grading")
    grading.extract_boxed = _boxed
    monkeypatch.setitem(sys.modules, env.__name__, env)
    monkeypatch.setitem(sys.modules, grading.__name__, grading)

    tables = {
        "POLARIS-Project/Polaris-Dataset-53K": [
            {"problem": "polaris 1", "answer": "3"},
            {"problem": "", "answer": "4"},
            {"problem": "polaris 2", "answer": "\\frac{1}{2}"},
        ],
        "zwhe99/DeepMath-103K": [
            {"question": "deep 1", "final_answer": "7", "difficulty": 6.0},
            {"question": "deep 2", "final_answer": ""},
            {"question": "deep 3", "final_answer": "x^2"},
        ],
    }

    def load_dataset(path, split=None, **kwargs):
        calls["load_dataset"].append((path, split))
        return _Rows(tables[path], calls["shuffles"])

    import datasets

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    return calls


class _Renderer:
    def __init__(self):
        self.conversations = []

    def build_generation_prompt(self, conversation):
        self.conversations.append(conversation)
        renderer = self

        class _Prompt:
            def to_ints(self):
                return [len(renderer.conversations)]

        return _Prompt()


def test_default_config_builds_todays_task():
    task = math_train.make_task(math_train.Config())

    assert task == math_task.MathTask(format_coef=math_task.FORMAT_COEF)
    assert (task.name, task.fewshot, task.dataset) == ("MATH", True, "math")


def test_default_prompt_keeps_the_fewshot_turn(fake_cookbook):
    renderer = _Renderer()

    math_task.MathTask().build_prompt("What is 2+3?", renderer)

    assert renderer.conversations == [
        [*PREFIX, {"role": "user", "content": "What is 2+3?" + SUFFIX}]
    ]


def test_fewshot_false_drops_the_prefix(fake_cookbook):
    renderer = _Renderer()
    task = math_train.make_task(math_train.Config(fewshot=False))

    task.build_prompt("What is 2+3?", renderer)
    task.make_evaluator([("test 1", "5")], renderer, sampling_params={}, n_test=None)

    assert renderer.conversations == [
        [{"role": "user", "content": "What is 2+3?" + SUFFIX}],
        [{"role": "user", "content": "test 1" + SUFFIX}],
    ]


def test_default_dataset_loads_hendrycks_math(fake_cookbook):
    problems = math_task.MathTask().load(seed=3)

    assert problems.train == [("train 2", "2"), ("train 1", "1")]
    assert problems.test == [("test 1", "5")]
    assert fake_cookbook["shuffles"] == [3]
    assert fake_cookbook["load_dataset"] == []


@pytest.mark.parametrize(
    ("dataset", "path", "name", "train"),
    [
        (
            "polaris",
            "POLARIS-Project/Polaris-Dataset-53K",
            "Polaris-53K",
            [("polaris 2", "\\frac{1}{2}"), ("polaris 1", "3")],
        ),
        (
            "deepmath",
            "zwhe99/DeepMath-103K",
            "DeepMath-103K",
            [("deep 3", "x^2"), ("deep 1", "7")],
        ),
    ],
)
def test_extra_datasets_map_rows_and_keep_math500_as_eval(
    fake_cookbook, dataset, path, name, train
):
    task = math_train.make_task(math_train.Config(dataset=dataset))

    problems = task.load(seed=7)

    assert task.name == name
    assert task.evaluation_name == "MATH-500"
    assert fake_cookbook["load_dataset"] == [(path, "train")]
    assert fake_cookbook["shuffles"] == [7]
    # Rows missing a question or an answer are dropped; answers are taken verbatim.
    assert problems.train == train
    assert problems.test == [("test 1", "5")]


def test_unknown_dataset_refuses_by_name_at_config_time():
    with pytest.raises(
        ValueError,
        match=r"unknown dataset 'gsm8k'; choose one of math, polaris, deepmath",
    ):
        math_train.Config(dataset="gsm8k")
    with pytest.raises(ValueError, match="unknown dataset 'gsm8k'"):
        math_task.MathTask(dataset="gsm8k")
    with pytest.raises(ValueError, match="unknown dataset 'gsm8k'"):
        math_task.load_problems("gsm8k")
