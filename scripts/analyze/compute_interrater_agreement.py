import fire
import os
import sys
import json
sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
from modules.analysis import load_ratings, compute_interrater_agreement


def main(folder):
    ratings = load_ratings(folder=folder)
    agreement = compute_interrater_agreement(ratings)
    print(json.dumps(agreement, indent=4))


if __name__ == "__main__":
    fire.Fire(main)
