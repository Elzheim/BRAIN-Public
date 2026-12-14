"""A registered forward-only CPU relation evidence example."""
import json
from brain_grid.pipeline import run_request, load_backend

def main():
    result = run_request(backend=load_backend("native", threads=2))
    for label, producer in result["producers"].items():
        print(label, "fixed16", len(producer["tokens16"]), "fixed96", len(producer["tokens96"]))
        print(json.dumps(json.loads(producer["tokens96"][0]), indent=2))

if __name__ == "__main__":
    main()
