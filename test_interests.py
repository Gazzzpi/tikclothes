import unittest

from interests import cluster_interests, normalize_vector


class InterestsTest(unittest.TestCase):
    def test_two_styles(self):
        rows = [(1, [1, 0], 3, "like"), (2, [0, 1], 2, "save"),
                (3, normalize_vector([9, 1]), 1, "view")]
        result = cluster_interests(rows)
        self.assertEqual(result[0]["representative_products"], [1, 3])
        self.assertAlmostEqual(result[0]["strength"], 4 / 6)
        self.assertEqual(result, cluster_interests(rows[::-1]))

    def test_limit(self):
        rows = [(1, [1, 0], 2, "save"), (2, [0, 1], 1, "view")]
        self.assertEqual(len(cluster_interests(rows, max_interests=1)), 1)

    def test_no_positive_samples(self):
        self.assertEqual(cluster_interests([(1, [1, 0], -1, "skip")]), [])

    def test_empty(self):
        self.assertEqual(cluster_interests([]), [])
