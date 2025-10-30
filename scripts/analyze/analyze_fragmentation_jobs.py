import fire
import json
import os
from nltk.tokenize import sent_tokenize


def main(filepath):
    with open(filepath, "r") as f:
        fragmentation_jobs = [json.loads(item) for item in f]

    report = {"n_stories": len(fragmentation_jobs),
              "n_fragments": 0,
              "n_sentences": 0,
              "n_good_fragments": 0,
              "n_too_short_fragments": 0,
              "n_too_long_fragments": 0,
              "n_one_sentence_fragments": 0,
              "n_two_sentence_fragments": 0,
              "n_three_sentence_fragments": 0,
              "n_four_sentence_fragments": 0,
              }

    for story_i, fragmentation_job in enumerate(fragmentation_jobs):
        story = fragmentation_job["story"]
        fragments = fragmentation_job["fragments"]
        n_fragments = len(fragments)
        report["n_fragments"] += n_fragments
        n_sentences_in_story = len(sent_tokenize(story))
        report["n_sentences"] += n_sentences_in_story
        print("STORY {}/{}: {}".format(story_i +
              1, len(fragmentation_jobs), story))
        for fragment_i, fragment in enumerate(fragments):
            print("FRAGMENT {}/{}: {}".format(fragment_i +
                  1, len(fragments), fragment))
            response = input(
                "Press S for too short, L for too long, or leave blank for good and hit enter: ")
            if response == "S":
                report["n_too_short_fragments"] += 1
            elif response == "L":
                report["n_too_long_fragments"] += 1
            else:
                report["n_good_fragments"] += 1
            n_sentences_in_fragment = len(sent_tokenize(fragment))
            if n_sentences_in_fragment == 1:
                report["n_one_sentence_fragments"] += 1
            elif n_sentences_in_fragment == 2:
                report["n_two_sentence_fragments"] += 1
            elif n_sentences_in_fragment == 3:
                report["n_three_sentence_fragments"] += 1
            elif n_sentences_in_fragment == 4:
                report["n_four_sentence_fragments"] += 1

    report["n_fragments_per_story"] = report["n_fragments"] / report["n_stories"]
    report["n_sentences_per_story"] = report["n_sentences"] / report["n_stories"]
    report["n_sentences_per_fragment"] = report["n_sentences"] / \
        report["n_fragments"]
    report["percent_good_fragments"] = report["n_good_fragments"] / \
        report["n_fragments"]
    report["percent_bad_fragments"] = (
        report["n_too_short_fragments"] + report["n_too_long_fragments"]) / report["n_fragments"]
    report["percent_bad_too_short_fragments"] = report["n_too_short_fragments"] / \
        report["n_fragments"]
    report["percent_bad_too_long_fragments"] = report["n_too_long_fragments"] / \
        report["n_fragments"]

    print(json.dumps(report, indent=4))

    report_filepath = os.path.join(os.path.split(
        filepath)[0], "fragmentation_jobs_report.json")
    with open(report_filepath, "w") as f:
        json.dump(report, f, indent=4)


if __name__ == "__main__":
    fire.Fire(main)
