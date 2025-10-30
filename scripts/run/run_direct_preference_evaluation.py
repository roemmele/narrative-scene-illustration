import fire
import json
import os
import sys
import logging
from tqdm import tqdm
sys.path.append(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.realpath(__file__)))))
from modules.pipeline import initialize, illustrationpair2preference


def load_illustration_pairs(filepath):
    with open(filepath, "r") as f:
        illustration_pairs = [json.loads(line) for line in f]
    return illustration_pairs


def main(config,
         credentials="../credentials.json",
         logging_level="INFO"):

    logging.getLogger().setLevel(logging_level)

    config_file = config
    config = initialize(config_file=config_file,
                        credentials_file=credentials)
    illustration_pairs = load_illustration_pairs(
        config["load_inputs_from_file"])

    failures = []
    for item in tqdm(illustration_pairs, desc="Evaluating pairwise preferences"):
        image1_path = "{}{}{}".format(
            config["images_server"],
            "/" if not config["images_server"].endswith("/") else "",
            item["illustration1"]["file"])
        image2_path = "{}{}{}".format(
            config["images_server"],
            "/" if not config["images_server"].endswith("/") else "",
            item["illustration2"]["file"])
        try:
            illustrationpair2preference(story=item["story"],
                                        fragment=item["fragment"],
                                        illustration1_id=item["illustration1"]["id"],
                                        illustration2_id=item["illustration2"]["id"],
                                        image1_path=image1_path,
                                        image2_path=image2_path)
        except Exception as e:
            logging.error(f"Failed to evaluate preference for item {item}")
            failures.append(item)

    print("Failures:", failures)
    print("Saved preferences to {}".format(config["save_outputs_to_folder"]))


if __name__ == "__main__":
    fire.Fire(main)
