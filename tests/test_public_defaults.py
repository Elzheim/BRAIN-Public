import inspect
import unittest
from brain.tlr_supplement import SupplementSession

class PublicDefaults(unittest.TestCase):
    def test_adaptive_supplement_requires_opt_in(self):
        self.assertIs(inspect.signature(SupplementSession.query).parameters["supplement"].default, False)
