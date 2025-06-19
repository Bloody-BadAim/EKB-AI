import unittest
import sys
import os

# Zorg dat het projectpad in sys.path staat
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.insert(0, PROJECT_ROOT)

def main():
    # Zoek en laad alle unittests in deze map
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=os.path.dirname(__file__), pattern="*_unit_test.py")

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if result.wasSuccessful():
        print("Alle QA/unittests zijn succesvol uitgevoerd!")
    else:
        print("Sommige QA/unittests zijn gefaald.")

if __name__ == "__main__":
    main()