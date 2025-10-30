import fire
import os
import sys
import json
sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
from modules.analysis import load_criteria_aligned_ratings, extract_criterion_level_responses, compute_criterion_level_response_agreement


def main(folder,
         select_rater_suffix=None):

    criteria_aligned_ratings, report = load_criteria_aligned_ratings(folder=folder,
                                                                     select_rater_suffix=select_rater_suffix)
    print("RATINGS REPORT:", "\n", json.dumps(report, indent=4))

    criterion_level_responses = extract_criterion_level_responses(
        criteria_aligned_ratings)
    criterion_level_agreement = compute_criterion_level_response_agreement(
        criterion_level_responses)
    print("CRITERION-LEVEL AGREEMENT:", "\n",
          json.dumps(criterion_level_agreement, indent=4))


if __name__ == "__main__":
    fire.Fire(main)
