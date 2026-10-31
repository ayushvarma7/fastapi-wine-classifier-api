import os
import sys

# The modules in src/ import each other by name (`from data import ...`),
# so src/ must be on the path when pytest runs from the project root.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
