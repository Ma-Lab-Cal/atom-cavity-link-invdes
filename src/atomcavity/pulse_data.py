"""Pulse tables for the multi-excitation and hyperfine-leak errors of a Gaussian pi pulse on the 87Rb D2 line.

    p2   : key = Gamma * t_p (dimensionless) -> P0, P1, P2 = P(no / one / >= 2 photons), c = P2 / (Gamma t_p)
    leak : key = t_p in ps                   -> excitation of the other hyperfine ground state ('numeric'; the
                                                'perturbative' estimate and the pulse bandwidth are for reference)
"""

PULSE = {'leak': {'10': {'bandwidth_GHz': 44.1, 'numeric': 0.928790558419704, 'perturbative': 2.308624149489592},
                  '100': {'bandwidth_GHz': 4.41, 'numeric': 6.309199316309275e-05,
                          'perturbative': 0.0031885099663822246},
                  '150': {'bandwidth_GHz': 2.94, 'numeric': 1.0967868625399793e-05,
                          'perturbative': 7.812190225500832e-07},
                  '200': {'bandwidth_GHz': 2.205, 'numeric': 6.627746038917471e-08,
                          'perturbative': 6.880687802531251e-12},
                  '300': {'bandwidth_GHz': 1.47, 'numeric': 1.8772632474162216e-14,
                          'perturbative': 2.4795448989200778e-26},
                  '50': {'bandwidth_GHz': 8.82, 'numeric': 0.15103655076541056, 'perturbative': 0.46781781937685213}},
         'p2': {'0.003': {'P0': 8.991711209965383e-07, 'P1': 0.9993479535412769, 'P2': 0.0006511472876020719,
                          'c': 0.2170490958673573},
                '0.01': {'P0': 9.954635049913531e-06, 'P1': 0.9978289497623507, 'P2': 0.002161095602599361,
                         'c': 0.2161095602599361},
                '0.03': {'P0': 8.867083327216103e-05, 'P1': 0.9935078560351448, 'P2': 0.006403473131583071,
                         'c': 0.21344910438610237},
                '0.1': {'P0': 0.0009505297973352797, 'P1': 0.9786080186117567, 'P2': 0.020441451590908044,
                        'c': 0.20441451590908044},
                '0.3': {'P0': 0.007741358244140885, 'P1': 0.9379922011930893, 'P2': 0.05426644056276975,
                        'c': 0.1808881352092325},
                '1.0': {'P0': 0.06229449155167184, 'P1': 0.8172328200591328, 'P2': 0.12047268838919534,
                        'c': 0.12047268838919534}}}
