import tempfile
import unittest

import exampleai


class ExampleAITests(unittest.TestCase):
    def test_persistent_memory_files(self):
        with tempfile.TemporaryDirectory() as directory:
            exampleai.configure(data_dir=directory)
            exampleai.remember("Call me Avyu")
            with open(directory + "/memory.json", "r", encoding="utf-8") as memory:
                self.assertIn("Call me Avyu", memory.read())

    def test_builtin_training(self):
        with tempfile.TemporaryDirectory() as directory:
            exampleai.configure(data_dir=directory)
            report = exampleai.train("ultrahard", include_dictionary=True)
            self.assertEqual(report["preset"], "ultrahard")
            self.assertGreaterEqual(report["records"], 1)
            with open(directory + "/traineddata.json", "r", encoding="utf-8") as trained:
                self.assertIn("English vocabulary seed", trained.read())

    def test_invalid_preset(self):
        with tempfile.TemporaryDirectory() as directory:
            exampleai.configure(data_dir=directory)
            with self.assertRaises(ValueError):
                exampleai.train("not-a-preset")


if __name__ == "__main__":
    unittest.main()
