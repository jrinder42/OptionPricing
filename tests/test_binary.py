import math
import os
import runpy
import unittest


class BinaryPriceTest(unittest.TestCase):
    def test_cash_and_asset_prices(self):
        path = os.path.join(os.path.dirname(__file__), '..', 'OptionPricing', 'Binary.py')
        binary = runpy.run_path(path)['Binary']
        # Set the strike to the median terminal price, so each side has probability 1/2.
        strike = 100 * math.exp((0.05 - 0.01 - 0.2**2 / 2) * 2)
        contract = binary(100, strike, 0.05, 0.2, 2, 0.01)
        for side, sign in [('call', 1), ('put', -1)]:
            self.assertAlmostEqual(contract.BlackScholes(side, 'con'),
                                   0.5 * math.exp(-0.1))
            fraction = (1 + sign * math.erf(0.2)) / 2
            self.assertAlmostEqual(contract.BlackScholes(side, 'aon'),
                                   100 * math.exp(-0.02) * fraction)
