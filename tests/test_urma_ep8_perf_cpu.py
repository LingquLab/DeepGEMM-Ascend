import json
import unittest

from summarize_urma_ep8_perf import summarize


def make_logs():
    data = []
    for rank in range(8):
        raw = []
        for rows in (1, 16):
            for base in (1000, 2000, 3000, 4000):
                raw += [999999] * 10 + [base * rows + rank] * 10
        data.append(json.dumps({"rank": rank, "stage": "transport_perf", "host_rc": 0,
                                "device_status": 0x600D, "detail": 0, "cycles": raw}))
    return data


class AggregateTest(unittest.TestCase):
    def test_rank_max_before_window_mean_and_warmup_trim(self):
        result = summarize(make_logs())
        self.assertEqual(result["cases"][0]["mte"]["rank_max_window_us"], [1.007, 4.007])
        self.assertEqual(result["cases"][0]["urma"]["rank_max_window_us"], [2.007, 3.007])
        self.assertEqual(result["cases"][1]["bytes_per_rank"], 163840)

    def test_incomplete_run_is_not_summary(self):
        data = make_logs()
        with self.assertRaisesRegex(ValueError, "missing ranks"):
            summarize(data[1:])
        with self.assertRaisesRegex(ValueError, "unexpected rank"):
            summarize(data + data[:1])
        bad = json.loads(data[0]); bad["cycles"][-1] = 0
        with self.assertRaisesRegex(ValueError, "incomplete"):
            summarize([json.dumps(bad), *data[1:]])


if __name__ == "__main__":
    unittest.main()
