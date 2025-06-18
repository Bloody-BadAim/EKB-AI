# voor start van het bestand graag 
# {jou_env}\Scripts\activate
# python Tests/United_test/unit_test_start.py 

import unittest

if __name__ == "__main__":
    # Voeg hier de namen van je testbestanden toe (zonder .py extensie)
    test_modules = [
        "Tests.United_test.documentProcessor_unit_test",
        "Tests.United_test.VectorStoreManager_unit_test"
    ]
    loader = unittest.TestLoader()
    suites = [loader.loadTestsFromName(name) for name in test_modules]
    alltests = unittest.TestSuite(suites)
    runner = unittest.TextTestRunner(verbosity=2)
    runner.run(alltests)