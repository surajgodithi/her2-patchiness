import math
import unittest

import numpy as np

from scripts.summarize_runs import arm_table, best_row, job_label, numbers, summarize, window_mean


def row(epoch, val_mse, since_best=None, strong=0.05, correlation=None):
    r = {"epoch": epoch, "val_mse": val_mse, "val_mse_per_case": {"wsi013": val_mse * 6},
         "val_patchiness": {"strong share": strong}}
    if since_best is not None:
        r["epochs_since_best"] = since_best
    if correlation is not None:
        r["val_correlation"] = {"within-case r": correlation}
    return r


class BestRowTest(unittest.TestCase):
    def test_picks_the_last_row_marked_as_a_new_best(self):
        rows = [row(1, 0.04, 0), row(2, 0.03, 0), row(3, 0.05, 1), row(4, 0.06, 2)]
        self.assertEqual(best_row(rows)["epoch"], 2)

    def test_falls_back_to_the_lowest_val_mse_without_the_key(self):
        rows = [row(1, 0.04), row(2, 0.02), row(3, 0.03)]
        self.assertEqual(best_row(rows)["epoch"], 2)

    def test_a_warm_up_epoch_with_the_lowest_mse_is_not_the_best(self):
        rows = [row(1, 0.01, 0), row(2, 0.02, 1), row(3, 0.03, 0)]
        self.assertEqual(best_row(rows)["epoch"], 3)


class WindowMeanTest(unittest.TestCase):
    def test_averages_epochs_3_to_10_only(self):
        rows = [row(e, float(e)) for e in range(1, 13)]
        self.assertAlmostEqual(window_mean(rows)["val MSE"], 6.5)
        self.assertAlmostEqual(window_mean(rows)["MSE wsi013"], 39.0)

    def test_a_number_missing_from_every_row_is_nan(self):
        rows = [row(e, 0.03) for e in range(1, 11)]
        self.assertTrue(math.isnan(window_mean(rows)["within-case r"]))


class NumbersTest(unittest.TestCase):
    def test_correlation_is_nan_when_absent_and_its_value_when_present(self):
        self.assertTrue(math.isnan(numbers(row(1, 0.03))["within-case r"]))
        self.assertEqual(numbers(row(1, 0.03, correlation=0.25))["within-case r"], 0.25)

    def test_order_is_mse_then_cases_then_patchiness_then_correlation(self):
        self.assertEqual(list(numbers(row(1, 0.03))), ["val MSE", "MSE wsi013", "strong share", "within-case r"])


class ArmTableTest(unittest.TestCase):
    def test_mean_and_sample_sd_over_runs(self):
        runs = [summarize([row(e, v, 0 if e == 1 else e - 1) for e in range(1, 11)]) for v in (0.01, 0.02, 0.03)]
        mean, sd = arm_table(runs)["at best"]["val MSE"]
        self.assertAlmostEqual(mean, 0.02)
        self.assertAlmostEqual(sd, np.std([0.01, 0.02, 0.03], ddof=1))

    def test_one_run_has_sd_zero(self):
        runs = [summarize([row(e, 0.02, 0) for e in range(1, 11)])]
        self.assertEqual(arm_table(runs)["window"]["val MSE"], (0.02, 0.0))


class JobLabelTest(unittest.TestCase):
    def test_uses_the_job_folder_when_the_run_sits_inside_one(self):
        self.assertEqual(job_label("runs/A-resnet50-448-sample-s1-20261110-021638/A-resnet50-448-sample-s1"),
                         "A-resnet50-448-sample-s1-20261110-021638")
        self.assertEqual(job_label("runs/A-resnet50-448-sample-s1"), "A-resnet50-448-sample-s1")


if __name__ == "__main__":
    unittest.main()
