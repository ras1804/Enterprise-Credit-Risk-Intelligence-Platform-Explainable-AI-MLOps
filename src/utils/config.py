import yaml

def load_params(path: str = "params.yaml") -> dict:
    with open(path, "r") as file:
        return yaml.safe_load(file)