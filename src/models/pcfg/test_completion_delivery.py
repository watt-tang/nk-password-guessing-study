import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import completion_delivery as delivery


class DeliveryTests(unittest.TestCase):
    def test_package_privacy_boundary(self):
        for name in ('src/models/pcfg/model.py','reports/member_B/completion/metrics.csv','src/models/pcfg/vendor/pcfg_cracker/LICENSE'):
            delivery.assert_public_member(name)
        for name in ('data/raw/input.pickle','src/models/pcfg/artifacts/guesses.txt','vendor/Rules/example.txt','../escape.py','C:/escape.py','reports/model.whl','reports/cache.pyc'):
            with self.assertRaises(ValueError):delivery.assert_public_member(name)

    def test_raw_copy_correct_hash_and_refuses_changed_existing_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);incoming=root/'incoming';incoming.mkdir();repo=root/'repo';repo.mkdir()
            payload=b'synthetic-data-only';(incoming/'toy.pickle').write_bytes(payload)
            spec={'sources':{'toy':{'sha256':hashlib.sha256(payload).hexdigest()}}}
            with patch.object(delivery.model,'REPO',repo),patch.object(delivery.cm,'REPORTS',repo/'reports'),patch.object(delivery,'RAW_DIRS',{'toy':'synthetic'}),patch.object(delivery,'manifest',return_value=spec):
                delivery.prepare_raw(incoming)
                destination=repo/'data/raw/toy.pickle'
                self.assertEqual(destination.read_bytes(),payload)
                destination.write_bytes(b'different')
                with self.assertRaises(FileExistsError):delivery.prepare_raw(incoming)
                self.assertEqual(destination.read_bytes(),b'different')


if __name__=='__main__':unittest.main()
