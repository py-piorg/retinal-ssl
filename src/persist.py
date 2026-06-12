# Save/load results as JSON (keys become strings).
import json, os

def save_results(results, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    serial = {arm: {str(f): v for f, v in res.items()} for arm, res in results.items()}
    json.dump(serial, open(path, "w"), indent=2)

def load_results(path):
    return json.load(open(path))
