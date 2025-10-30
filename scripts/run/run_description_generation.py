import os
import sys
import json
import fire
import logging
from tqdm import tqdm
sys.path.append(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.realpath(__file__)))))
from modules.pipeline import initialize, fragment2description


def main(config,
         credentials="../credentials.json",
         logging_level="INFO"):

    logging.getLogger().setLevel(logging_level)

    config_file = config
    config = initialize(config_file=config_file,
                        credentials_file=credentials)

    with open(config["load_inputs_from_file"]) as f:
        fragment_items = [json.loads(item) for item in f]

    failures = []
    for fragment_item in tqdm(fragment_items, desc="Generating descriptions"):
        try:
            fragment2description(story_id=fragment_item.get("story_id", None),
                                 story=fragment_item["story"],
                                 fragment_id=fragment_item["id"],
                                 fragment=fragment_item["fragment"],
                                 position=fragment_item["position"])
        except Exception as e:
            if isinstance(e, KeyboardInterrupt):
                raise
            logging.error("Failed to generate description for fragment {}. Error: {}".format(
                fragment_item["id"], e))
            failures.append(fragment_item)

    print("Failures:", failures)
    print("Saved descriptions to {}".format(config["save_outputs_to_folder"]))


if __name__ == "__main__":
    fire.Fire(main)
