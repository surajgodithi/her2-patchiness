import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from scripts.sagemaker_entry import hf_token_env, nvidia_lib_dirs, train_command, uv_env
from scripts.sagemaker_launch import ENTRY, HF_SECRET, job_environment, job_name, launch_encoder, training_request


class JobNameTest(unittest.TestCase):
    def test_run_name_plus_utc_time(self):
        now = datetime(2026, 11, 9, 8, 5, 3, tzinfo=timezone.utc)
        self.assertEqual(job_name("A-resnet50-448-sample-s0", now), "A-resnet50-448-sample-s0-20261109-080503")

    def test_invalid_names_are_rejected(self):
        with self.assertRaises(ValueError):
            job_name("A_resnet50", datetime(2026, 11, 9, tzinfo=timezone.utc))


class TrainingRequestTest(unittest.TestCase):
    def setUp(self):
        self.request = training_request(
            "job-1", {"arm": "A", "max-steps": 300}, "bucket", "arn:role", "s3://bucket/code/abc.tar.gz",
            "us-east-1", "ml.g6.xlarge", 12, "abc",
        )

    def test_hyperparameters_are_json_strings_with_the_entry_and_code(self):
        decoded = {k: json.loads(v) for k, v in self.request["HyperParameters"].items()}
        self.assertEqual(decoded["sagemaker_program"], ENTRY)
        self.assertEqual(decoded["sagemaker_submit_directory"], "s3://bucket/code/abc.tar.gz")
        self.assertEqual(decoded["arm"], "A")
        self.assertEqual(decoded["max-steps"], 300)
        self.assertTrue(all(isinstance(v, str) for v in self.request["HyperParameters"].values()))

    def test_data_outputs_instance_and_time_cap(self):
        self.assertEqual(self.request["InputDataConfig"][0]["DataSource"]["S3DataSource"]["S3Uri"], "s3://bucket/data/")
        self.assertEqual(self.request["CheckpointConfig"]["S3Uri"], "s3://bucket/runs/job-1/")
        self.assertEqual(self.request["ResourceConfig"]["InstanceType"], "ml.g6.xlarge")
        self.assertEqual(self.request["StoppingCondition"]["MaxRuntimeInSeconds"], 12 * 3600)

    def test_entry_script_exists(self):
        self.assertTrue((Path(__file__).resolve().parents[1] / ENTRY).is_file())

    def test_no_environment_unless_given(self):
        self.assertNotIn("Environment", self.request)
        request = training_request("job-1", {"arm": "C"}, "bucket", "arn:role", "s3://c", "us-east-1",
                                   "ml.g6.xlarge", 12, "abc", environment={"HF_TOKEN_SECRET": HF_SECRET})
        self.assertEqual(request["Environment"], {"HF_TOKEN_SECRET": HF_SECRET})


class ArmCLaunchTest(unittest.TestCase):
    def test_each_arm_gets_its_encoder(self):
        self.assertEqual(launch_encoder("A", None, None), "resnet50")
        self.assertEqual(launch_encoder("C", None, None), "uni2h")
        self.assertEqual(launch_encoder("D", "C", None), "uni2h")
        self.assertEqual(launch_encoder("D", "B", None), "resnet50")
        with self.assertRaises(ValueError):
            launch_encoder("C", None, "resnet50")
        with self.assertRaises(ValueError):
            launch_encoder("D", None, None)

    def test_every_job_gets_the_commit_and_only_uni2h_jobs_the_secret_name_never_a_token(self):
        self.assertEqual(job_environment("resnet50", "abc1234"), {"HER2PATCH_COMMIT": "abc1234"})
        env = job_environment("uni2h", "abc1234")
        self.assertEqual(env["HER2PATCH_COMMIT"], "abc1234")
        self.assertEqual(env["HF_TOKEN_SECRET"], HF_SECRET)
        self.assertNotIn("HF_TOKEN", env)
        self.assertTrue(env["HF_HOME"].startswith("/opt/ml/"))  # weights land on the job's 50 GB volume


class HfTokenEnvTest(unittest.TestCase):
    def test_token_is_fetched_from_the_named_secret(self):
        asked = []
        env = hf_token_env({"HF_TOKEN_SECRET": "her2patch/hf-token"}, fetch=lambda name: asked.append(name) or "tok")
        self.assertEqual(env, {"HF_TOKEN": "tok"})
        self.assertEqual(asked, ["her2patch/hf-token"])

    def test_nothing_is_fetched_without_a_secret_name(self):
        self.assertEqual(hf_token_env({}, fetch=lambda name: self.fail("fetched")), {})


class UvEnvTest(unittest.TestCase):
    def test_container_python_and_library_paths_are_dropped(self):
        env = uv_env({"PYTHONPATH": "/usr/local/lib/python3.13", "PYTHONHOME": "/usr/local",
                      "LD_LIBRARY_PATH": "/usr/local/cuda/lib64", "PATH": "/bin"})
        self.assertEqual(env, {"PATH": "/bin"})

    def test_library_path_is_the_installed_nvidia_folders(self):
        env = uv_env({"LD_LIBRARY_PATH": "/usr/local/cuda/lib64"}, lib_dirs=["/v/nvidia/cudnn/lib", "/v/nvidia/cu13/lib"])
        self.assertEqual(env["LD_LIBRARY_PATH"], "/v/nvidia/cudnn/lib:/v/nvidia/cu13/lib")

    def test_nvidia_folders_are_found_in_the_venv(self):
        with tempfile.TemporaryDirectory() as d:
            lib = Path(d) / "lib/python3.11/site-packages/nvidia/cudnn/lib"
            lib.mkdir(parents=True)
            (lib / "libcudnn.so.9").touch()
            self.assertEqual(nvidia_lib_dirs(Path(d)), [str(lib)])


class TrainCommandTest(unittest.TestCase):
    def test_job_arguments_override_workers_but_not_paths(self):
        cmd = train_command(["--arm", "B", "--workers", "2", "--out", "elsewhere"], data=Path("/d"),
                            tiles=Path("/t"), out=Path("/o"))
        self.assertLess(cmd.index("4"), cmd.index("2"))  # the job's --workers comes last, so it wins
        self.assertEqual(cmd[-8:], ["--tiles", "/t", "--labels", "/d/labels",
                                    "--scores", "/d/HER2match_scores.csv", "--out", "/o"])


if __name__ == "__main__":
    unittest.main()
