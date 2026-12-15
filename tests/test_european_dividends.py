import math
import os
import runpy
import unittest


class DividendDriftTest(unittest.TestCase):
    def test_zero_shock_payoffs(self):
        path = os.path.join(os.path.dirname(__file__), '..', 'OptionPricing', 'European.py')
        # Fix the normal draw so the test has no Monte Carlo sampling error.
        european = runpy.run_path(path)['European']
        european.MonteCarlo.__globals__['gauss'] = lambda mean, sigma: 0.0
        for dividend in (0.0, 0.06):
            terminal = 100 * math.exp((0.05 - dividend - 0.5 * 0.2**2) * 2)
            for side, strike, sign in [('Call', 80, 1), ('Put', 120, -1)]:
                contract = european(100, strike, 0.05, 0.2, 2, dividend)
                expected = math.exp(-0.05 * 2) * max(0, sign * (terminal - strike))
                self.assertAlmostEqual(contract.MonteCarlo(side, 1), expected)
