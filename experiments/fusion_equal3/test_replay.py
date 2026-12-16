"""Budget/accounting checks use synthetic strings only."""
import io
from pathlib import Path
import tempfile
import unittest

import run as replay


class ReplayTests(unittest.TestCase):
    def test_one_shared_budget_and_fixed_component_allocation(self):
        files = [io.BytesIO(b'a0\na1\na2\n'), io.BytesIO(b'b0\nb1\nb2\n'), io.BytesIO(b'c0\nc1\nc2\n')]
        reader = replay.FixedCycleReader(files, 7)
        self.assertEqual([reader.readline() for _ in range(7)],
                         [b'a0\n', b'b0\n', b'c0\n', b'a1\n', b'b1\n', b'c1\n', b'a2\n'])
        self.assertEqual(reader.readline(), b'')
        self.assertEqual(files[1].read(), b'b2\n')
        self.assertEqual(files[2].read(), b'c2\n')

    def test_duplicates_case_and_boundary_spaces_keep_their_budget(self):
        reader = replay.FixedCycleReader([io.BytesIO(b' Same \n'), io.BytesIO(b' Same \n'),
                                           io.BytesIO(b'same\n')], 3)
        output = io.BytesIO()
        tee = replay.TeeReader(reader, output)
        for _ in range(3):
            self.assertIsNotNone(replay.VALID.fullmatch(tee.readline()))
        self.assertEqual(tee.count, 3)
        self.assertEqual(output.getvalue(), b' Same \n Same \nsame\n')

    def test_exhausted_component_cannot_silently_change_weights(self):
        reader = replay.FixedCycleReader([io.BytesIO(b''), io.BytesIO(b'b\n'), io.BytesIO(b'c\n')], 3)
        with self.assertRaises(ValueError):
            reader.readline()

    def test_mismatched_copy_does_not_overwrite_existing_evidence(self):
        replay.ART.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=replay.ART) as temp:
            source, target = Path(temp)/'source.txt', Path(temp)/'target.txt'
            source.write_bytes(b'expected\n')
            target.write_bytes(b'previous\n')
            with self.assertRaises(FileExistsError):
                replay.copy_verified(source, target, replay.digest(source))
            self.assertEqual(target.read_bytes(), b'previous\n')


if __name__ == '__main__':
    unittest.main()
