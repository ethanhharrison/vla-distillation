import unittest

from pipeline.transition_labels.batch_window import decide


class ExecutionWindowTest(unittest.TestCase):
    def run_tick(self, prior, t, **overrides):
        kwargs = dict(
            executing=0,
            already_funded=False,
            last_settled=None,
            direct_recent=0,
            direct_accepted=None,
            finish_budget=False,
        )
        return decide(prior, t, **{**kwargs, **overrides})

    def test_overlapping_old_files_do_not_admit_or_lend_even_if_cold(self):
        prior = {"lend": True, "cold": 512}
        for t in range(0, 601, 20):
            prior = self.run_tick(
                prior, t, executing=512 - t // 20, direct_accepted=t * 9
            )
            self.assertFalse(prior["may_submit_one_batch"])
            self.assertFalse(prior["lend"])
        for t in (600, 630, 664):
            prior = self.run_tick(prior, t, last_settled=600, direct_accepted=10000 + t)
            self.assertFalse(prior["may_submit_one_batch"] or prior["lend"])
        prior = self.run_tick(prior, 665, last_settled=600, direct_accepted=11000)
        self.assertTrue(prior["lend"])
        self.assertFalse(prior["may_submit_one_batch"])

    def test_lending_reclaims_a_full_minute_before_single_file_or_budget_tail(self):
        prior = self.run_tick({}, 0, direct_accepted=3)
        self.assertTrue(prior["lend"])
        for t in (10, 30, 74):
            prior = self.run_tick(prior, t, direct_accepted=1000, finish_budget=True)
            self.assertFalse(prior["lend"] or prior["may_submit_one_batch"])
        prior = self.run_tick(
            prior, 75, direct_recent=681, direct_accepted=1010, finish_budget=True
        )
        self.assertFalse(prior["may_submit_one_batch"])
        prior = self.run_tick(
            prior, 76, direct_recent=680, direct_accepted=1010, finish_budget=True
        )
        self.assertTrue(prior["may_submit_one_batch"])
        for t in (99, 150, 700):
            prior = self.run_tick(
                prior, t, executing=1, direct_accepted=1000, finish_budget=True
            )
            self.assertFalse(prior["lend"] or prior["may_submit_one_batch"])
        prior = self.run_tick(prior, 764, last_settled=700, finish_budget=True)
        self.assertFalse(prior["may_submit_one_batch"])
        self.assertTrue(
            self.run_tick(prior, 765, last_settled=700, finish_budget=True)[
                "may_submit_one_batch"
            ]
        )

    def test_fallback_on_measured_slow_service_and_never_forget_paid_unsent(self):
        prior = {}
        for t in range(0, 420, 20):
            prior = self.run_tick(prior, t, direct_accepted=100 + t // 10)
        self.assertLess(prior["observed_direct_labels_per_min"], 10)
        self.assertTrue(prior["may_submit_one_batch"])
        prior = self.run_tick(prior, 421, direct_accepted=0)
        self.assertIsNone(prior["observed_direct_labels_per_min"])
        self.assertFalse(prior["lend"])
        prior = self.run_tick({}, 500, direct_accepted=50000, already_funded=True)
        self.assertFalse(prior["lend"] or prior["may_submit_one_batch"])
        self.assertTrue(
            self.run_tick(prior, 566, direct_accepted=52000, already_funded=True)[
                "may_submit_one_batch"
            ]
        )
