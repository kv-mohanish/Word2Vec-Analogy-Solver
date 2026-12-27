import unittest
from analogy import solve, DemoVectors

class AnalogyTests(unittest.TestCase):
    def test_queen(self):
        self.assertEqual(solve(DemoVectors(), "MAN", "king", "woman")[0][0], "queen")
    def test_unknown(self):
        with self.assertRaisesRegex(ValueError,"vocabulary"):
            solve(DemoVectors(),"unknown","king","woman")
    def test_missing(self):
        with self.assertRaises(ValueError):
            solve(DemoVectors(),"","king","woman")
    def test_order_and_exclusions(self):
        result=solve(DemoVectors(),"man","king","woman",2)
        self.assertEqual(len(result),2)
        self.assertGreaterEqual(result[0][1],result[1][1])
        self.assertFalse(set(["man","king","woman"]) & {item[0] for item in result})

if __name__=="__main__":
    unittest.main()
