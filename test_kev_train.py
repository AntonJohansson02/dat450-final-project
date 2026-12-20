import tomllib
import unittest
from pathlib import Path

import kev_train

CONFIG = {
    "kev": "org/kev",
    "learning_rate": 2e-5,
    "epochs": 2,
    "batch": 4,
    "accum": 2,
    "weight_decay": 0.01,
    "head_lr": 0.0,
    "label_smoothing": 0.0,
    "lora": 16,
    "length_sort": 1,
    "max_state": 8192,
    "dtype": "bf16",
    "checkpointing": 1,
    "seed": 0,
}


def decode(token_ids: list[int]) -> str:
    return " ".join(str(token_id) for token_id in token_ids)


class LastPartTests(unittest.TestCase):
    def test_keeps_the_last_tokens_when_they_fit(self) -> None:
        token_ids = list(range(100))
        text = kev_train.last_part_that_fits(token_ids, decode, lambda text: True, 40)
        self.assertEqual(text, decode(list(range(61, 100))))

    def test_gives_up_tokens_from_the_start_until_the_text_fits(self) -> None:
        token_ids = list(range(100))

        def fits_text(text: str) -> bool:
            return len(text.split()) <= 20

        text = kev_train.last_part_that_fits(token_ids, decode, fits_text, 40)
        self.assertEqual(text, decode(list(range(80, 100))))

    def test_fails_when_nothing_fits(self) -> None:
        with self.assertRaises(ValueError):
            kev_train.last_part_that_fits(list(range(100)), decode, lambda text: False, 40)


class KernelTests(unittest.TestCase):
    def test_returns_the_installed_versions(self) -> None:
        config = {"kernels": {"triton": "3.7.1", "causal-conv1d": "1.7.0"}}
        installed = {"triton": "3.7.1", "causal-conv1d": "1.7.0+cu12torch2.8cxx11abiTRUE"}
        self.assertEqual(kev_train.kernel_versions(config, installed.__getitem__), installed)

    def test_stops_when_a_package_is_missing(self) -> None:
        def version(package: str) -> str:
            raise kev_train.importlib.metadata.PackageNotFoundError(package)

        with self.assertRaises(ValueError):
            kev_train.kernel_versions({"kernels": {"triton": "3.7.1"}}, version)

    def test_stops_on_another_version(self) -> None:
        with self.assertRaises(ValueError):
            kev_train.kernel_versions({"kernels": {"triton": "3.7.1"}}, lambda package: "3.6.0")


class OutputTests(unittest.TestCase):
    def test_stops_when_the_output_exists(self) -> None:
        with self.assertRaises(ValueError):
            kev_train.check_new_output(Path(__file__))

    def test_accepts_a_new_output(self) -> None:
        kev_train.check_new_output(Path(__file__).parent / "no-such-output")


class TrainCommandTests(unittest.TestCase):
    def test_every_setting_reaches_the_trainer(self) -> None:
        flags = ["--base", "org/base", "--head_dim", "128"]
        command = kev_train.train_command(CONFIG, flags, Path("/data/train.jsonl"), Path("/data/model"))
        self.assertEqual(command[1:3], ["-m", "kev.train"])
        pairs = dict(zip(command[3::2], command[4::2]))
        self.assertEqual(pairs["--data"], str(Path("/data/train.jsonl")))
        self.assertEqual(pairs["--init_from"], "org/kev")
        self.assertEqual(pairs["--base"], "org/base")
        self.assertEqual(pairs["--head_dim"], "128")
        self.assertEqual(pairs["--lr"], "2e-05")
        self.assertEqual(pairs["--epochs"], "2")
        self.assertEqual(pairs["--batch"], "4")
        self.assertEqual(pairs["--accum"], "2")
        self.assertEqual(pairs["--weight_decay"], "0.01")
        self.assertEqual(pairs["--head_lr"], "0.0")
        self.assertEqual(pairs["--label_smoothing"], "0.0")
        self.assertEqual(pairs["--lora"], "16")
        self.assertEqual(pairs["--max_state"], "8192")
        self.assertEqual(pairs["--out"], str(Path("/data/model")))


def read_config(name: str) -> dict:
    path = Path(__file__).parent / "configs" / f"{name}.toml"
    return tomllib.loads(path.read_text(encoding="utf-8"))


class ConfigTests(unittest.TestCase):
    def test_training_configs_differ_only_in_data_output_and_seed(self) -> None:
        first = read_config("kev-train-mixed-seed0")
        for setting in ("mixed", "random"):
            for seed in (0, 1, 2):
                expected = dict(
                    first,
                    inputs=f"outputs/kev-inputs/train-{setting}.jsonl",
                    output_dir=f"outputs/kev-{setting}-seed{seed}",
                    seed=seed,
                )
                self.assertEqual(read_config(f"kev-train-{setting}-seed{seed}"), expected)

    def test_training_configs_hold_every_setting_of_the_command(self) -> None:
        config = read_config("kev-train-mixed-seed0")
        command = kev_train.train_command(config, [], Path("/data/train.jsonl"), Path("/data/model"))
        pairs = dict(zip(command[3::2], command[4::2]))
        self.assertEqual(pairs["--init_from"], config["kev"])
        self.assertEqual(pairs["--lora"], "16")

    def test_every_model_is_scored_on_validation_and_test(self) -> None:
        untrained = read_config("kev-score-untrained-validation")
        load_options = {
            "dtype": "fp32",
            "merge": True,
            "attn": "sdpa",
            "lora_scale": 1.0,
            "temperature": 1.0,
            "backend": "torch",
            "cuda_graphs": False,
            "fused": False,
        }
        for name, value in load_options.items():
            self.assertEqual(untrained[name], value)
        self.assertEqual(untrained["model"], untrained["kev"])
        models = {"untrained": untrained["model"]}
        for setting in ("mixed", "random"):
            for seed in (0, 1, 2):
                training = read_config(f"kev-train-{setting}-seed{seed}")
                models[f"{setting}-seed{seed}"] = training["output_dir"] + "/model"
        for name, model in models.items():
            for split in ("validation", "test"):
                expected = dict(
                    untrained,
                    inputs=f"outputs/kev-inputs/{split}.jsonl",
                    output_dir=f"outputs/kev-score-{name}-{split}",
                    model=model,
                )
                self.assertEqual(read_config(f"kev-score-{name}-{split}"), expected)

    def test_the_released_model_answers_with_the_scoring_settings(self) -> None:
        for split in ("validation", "test"):
            scoring = read_config(f"kev-score-untrained-{split}")
            del scoring["max_state"]
            expected = dict(
                scoring,
                inputs=f"outputs/kev-inputs/answers-{split}.jsonl",
                output_dir=f"outputs/kev-answer-{split}",
            )
            self.assertEqual(read_config(f"kev-answer-{split}"), expected)


if __name__ == "__main__":
    unittest.main()
