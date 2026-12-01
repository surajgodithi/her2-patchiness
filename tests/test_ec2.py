import unittest

from scripts.ec2_launch import (USER_DATA, Failed, check_predicts, check_runs, instance_request, launch_in_some_zone,
                                needs_hf_token, user_data)


class CheckRunsTest(unittest.TestCase):
    def test_plain_arguments_are_split(self):
        self.assertEqual(check_runs(["--arm D --base A --moran-weight 0.01"]),
                         [["--arm", "D", "--base", "A", "--moran-weight", "0.01"]])

    def test_shell_characters_are_refused(self):
        for bad in ["--arm A; rm -rf /", "--arm $(whoami)", "--arm A`x`", ""]:
            with self.assertRaises(ValueError):
                check_runs([bad])

    def test_paths_and_workers_are_left_to_the_startup_script(self):
        with self.assertRaises(ValueError):
            check_runs(["--arm A --out elsewhere"])


class HfTokenTest(unittest.TestCase):
    def test_only_uni2h_runs_need_the_token(self):
        self.assertFalse(needs_hf_token(check_runs(["--arm A", "--arm D --base A"])))
        self.assertTrue(needs_hf_token(check_runs(["--arm A", "--arm C"])))
        self.assertTrue(needs_hf_token(check_runs(["--arm D --base C --moran-weight 0.01"])))


class UserDataTest(unittest.TestCase):
    def test_settings_come_first_and_the_template_follows(self):
        data = user_data(USER_DATA.read_text(), "bucket-1", "abc1234", 1.5,
                         check_runs(["--arm A --max-steps 300", "--arm B"]))
        lines = data.split("\n")
        self.assertEqual(lines[0], "#!/bin/bash")
        self.assertEqual(lines[1:5], ["BUCKET=bucket-1", "COMMIT=abc1234", "MAX_MINUTES=90", "HF_SECRET=''"])
        self.assertEqual(lines[5:7], ["RUNS='--arm A --max-steps 300", "--arm B'"])
        self.assertEqual(data.count("#!/bin/bash"), 1)
        self.assertIn('shutdown -h "+${MAX_MINUTES}"', data)

    def test_uni2h_runs_get_the_secret_name_not_a_token(self):
        data = user_data(USER_DATA.read_text(), "b", "c", 20, check_runs(["--arm C"]))
        self.assertIn("HF_SECRET=her2patch/hf-token", data)
        self.assertNotIn("HF_TOKEN=hf_", data)


class PredictsTest(unittest.TestCase):
    FOLDER = "C-uni2h-448-sample-s1-20261111-181026/C-uni2h-448-sample-s1"

    def test_folder_then_plain_arguments(self):
        self.assertEqual(check_predicts([f"{self.FOLDER} --arm C --split test --final"]),
                         [[self.FOLDER, "--arm", "C", "--split", "test", "--final"]])

    def test_bad_folders_and_arguments_are_refused(self):
        for bad in ["--arm C --split test", "../x --arm C", "a/b/c --arm C", f"{self.FOLDER} --arm C;ls",
                    f"{self.FOLDER} --arm A --out x", f"{self.FOLDER}"]:
            with self.assertRaises(ValueError, msg=bad):
                check_predicts([bad])

    def test_uni2h_predictions_get_the_secret_name(self):
        resnet = check_predicts(["A-x/A --arm A --split test --final"])
        self.assertIn("HF_SECRET=''", user_data(USER_DATA.read_text(), "b", "c", 1, [], resnet))
        uni2h = check_predicts([f"{self.FOLDER} --arm C --split test --final"])
        data = user_data(USER_DATA.read_text(), "b", "c", 1, [], uni2h)
        self.assertIn("HF_SECRET=her2patch/hf-token", data)
        self.assertIn(f"PREDICTS='{self.FOLDER} --arm C --split test --final'", data)


class InstanceRequestTest(unittest.TestCase):
    def test_terminates_on_shutdown_and_carries_the_script(self):
        request = instance_request("ami-1", "g6.xlarge", "subnet-1", "/tmp/x/user_data.sh", "her2patch-x")
        pairs = dict(zip(request, request[1:]))
        self.assertEqual(pairs["--instance-initiated-shutdown-behavior"], "terminate")
        self.assertEqual(pairs["--iam-instance-profile"], "Name=her2patch-ec2")
        self.assertEqual(pairs["--user-data"], "file:///tmp/x/user_data.sh")
        self.assertIn("HttpTokens=required", pairs["--metadata-options"])


class ZoneTest(unittest.TestCase):
    def test_moves_to_the_next_zone_only_when_one_is_full(self):
        def launch(subnet):
            if subnet == "a":
                raise Failed("InsufficientInstanceCapacity in us-east-1a")
            return f"i-{subnet}"
        self.assertEqual(launch_in_some_zone(["a", "b", "c"], launch), "i-b")

    def test_other_errors_stop_at_once(self):
        def launch(subnet):
            raise Failed("UnauthorizedOperation")
        with self.assertRaises(Failed):
            launch_in_some_zone(["a", "b"], launch)


if __name__ == "__main__":
    unittest.main()
