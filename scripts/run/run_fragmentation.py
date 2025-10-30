import sys
import os
import fire
import logging
import random
from tqdm import tqdm
sys.path.append(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.realpath(__file__)))))
from modules.pipeline import initialize, story2fragments


def main(config,
         credentials="../credentials.json",
         logging_level="INFO",
         random_seed=42):

    logging.getLogger().setLevel(logging_level)

    config_file = config
    config = initialize(config_file=config_file,
                        credentials_file=credentials)

    stories = []
    with open(config["load_inputs_from_file"]) as f:
        for i, text in enumerate(f):
            story_id = "{}_{}".format(os.path.split(
                config["load_inputs_from_file"])[-1].split(".")[0], i)
            stories.append((story_id, text.strip(),))

    if config.get("input_selection_method", None) == "random":
        random.seed(random_seed)
        random.shuffle(stories)
    if config.get("limit_to_n_inputs", None):
        stories = stories[:config["limit_to_n_inputs"]]

    failures = []
    for story_id, story in tqdm(stories, desc="Generating fragments"):
        try:
            story2fragments(story=story, story_id=story_id)
        except Exception as e:
            if isinstance(e, KeyboardInterrupt):
                raise
            logging.error(
                "Failed to generate fragments for story {}. Error: {}".format(story_id, e))
            failures.append(story)

    print("Failures:", failures)
    print("Saved fragmentation to {}".format(config["save_outputs_to_folder"]))


if __name__ == "__main__":
    fire.Fire(main)
