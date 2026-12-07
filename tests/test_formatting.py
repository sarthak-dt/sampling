import unittest

from sampling_validation.formatting import format_file_size


class FileSizeFormattingTests(unittest.TestCase):
    def test_formats_bytes_kilobytes_megabytes_and_gigabytes(self):
        self.assertEqual(format_file_size(512), "512 B")
        self.assertEqual(format_file_size(1536), "1.50 KB")
        self.assertEqual(format_file_size(78 * 1024 * 1024), "78.00 MB")
        self.assertEqual(format_file_size(2 * 1024**3), "2.00 GB")


if __name__ == "__main__":
    unittest.main()
