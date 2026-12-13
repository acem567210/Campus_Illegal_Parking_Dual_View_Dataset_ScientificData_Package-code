import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

CODE = Path(__file__).resolve().parents[1] / "code"


class WorkflowTests(unittest.TestCase):
    def test_custom_paths_and_test_split(self):
        api = MagicMock()
        model = api.YOLO.return_value
        for script in ("train_yolo11", "evaluate_yolo11"):
            argv = [script, "--data", "my data.yaml", "--project", "my runs"]
            if script.startswith("evaluate"):
                argv.extend(["--weights", "chosen.pt"])
            with patch.dict(sys.modules, ultralytics=api), patch.object(
                sys, "argv", argv
            ), patch.object(Path, "is_file", return_value=True):
                runpy.run_path(str(CODE / (script + ".py")), run_name="__main__")
        for call in (model.train.call_args, model.val.call_args):
            self.assertEqual(call.kwargs["data"], str(Path("my data.yaml").resolve()))
            self.assertEqual(call.kwargs["project"], str(Path("my runs").resolve()))
        api.YOLO.assert_called_with(str(Path("chosen.pt").resolve()))
        self.assertEqual(model.val.call_args.kwargs["split"], "test")

    def test_missing_config_stops_before_model_load(self):
        api = MagicMock()
        with patch.dict(sys.modules, ultralytics=api), patch.object(
            sys, "argv", ["train", "--data", "missing.yaml"]
        ), patch.object(Path, "is_file", return_value=False), patch("sys.stderr"):
            with self.assertRaises(SystemExit) as error:
                runpy.run_path(str(CODE / "train_yolo11.py"), run_name="__main__")
        self.assertEqual(error.exception.code, 2)
        api.YOLO.assert_not_called()


if __name__ == "__main__":
    unittest.main()
