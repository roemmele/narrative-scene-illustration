import os
import sys
import json
import fire
import logging
import copy
import time
from tqdm import tqdm
sys.path.append(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.realpath(__file__)))))
from modules.pipeline import initialize, fragment2criteria


def main(config,
         credentials="../credentials.json",
         logging_level="INFO"):

    logging.getLogger().setLevel(logging_level)

    config_file = config
    config = initialize(config_file=config_file,
                        credentials_file=credentials)

    with open(config["load_inputs_from_file"]) as f:
        items = [json.loads(item) for item in f]

    failures = []
    for item in tqdm(items, desc="Generating evaluation criteria"):
        try:
            fragment2criteria(story=item["story"],
                              fragment_id=item["id"],
                              fragment=item["fragment"],
                              position=item["position"])
        except Exception as e:
            if isinstance(e, KeyboardInterrupt):
                raise
            logging.error("Failed to generate criteria for {}. Error: {}".format(
                item["id"], e))
            failures.append(copy.deepcopy(item))

    print("Failures:", failures)
    if failures:
        failures_file = os.path.join(
            config["save_outputs_to_folder"], "failed_criteria_generation_inputs_{}.jsonl".format(int(time.time())))
        with open(failures_file, "w") as f:
            f.write("\n".join([json.dumps(item, ensure_ascii=False)
                    for item in failures]))
        print("Saved failures to {}".format(failures_file))
    print("Saved criteria to {}".format(config["save_outputs_to_folder"]))


if __name__ == "__main__":
    fire.Fire(main)
