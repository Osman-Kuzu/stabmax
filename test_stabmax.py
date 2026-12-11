import unittest
import stabmax as m

class T(unittest.TestCase):
    def test_sums_to_one(self):
        out = m.softmax([1.0, 2.0, 3.0])
        self.assertAlmostEqual(sum(out), 1.0)
        self.assertGreater(out[2], out[1])

    def test_large_logits(self):
        out = m.softmax([1000.0, 1000.0])
        self.assertAlmostEqual(out[0], 0.5)
        self.assertAlmostEqual(out[1], 0.5)

    def test_empty(self):
        with self.assertRaises(ValueError):
            m.softmax([])


    def test_rows(self):
        rows = m.softmax_rows([[1000.0, 1000.0]])
        self.assertAlmostEqual(rows[0][0], 0.5)

if __name__ == "__main__":
    unittest.main()
