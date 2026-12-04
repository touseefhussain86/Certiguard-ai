"""Generate genuine + tampered certificate dataset (20 + 20) with ground-truth labels."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from src.certificate import generate_dataset

if __name__ == "__main__":
    records = generate_dataset(n_genuine=20, n_tampered=20)
    print(f"Generated {len(records)} certificates:")
    for path, label, t in records:
        print(f"  {'TAMPERED' if label else 'GENUINE '}  {path}  ({t})")
