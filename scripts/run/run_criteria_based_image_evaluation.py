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
from modules.pipeline import initialize, criteria2rating
from modules.utils import filter_items


def main(config,
         credentials="../credentials.json",
         logging_level="INFO"):

    logging.getLogger().setLevel(logging_level)

    config_file = config
    config = initialize(config_file=config_file,
                        credentials_file=credentials)

    if config.get("load_eval_items_from_file", None):
        with open(config["load_eval_items_from_file"]) as f:
            eval_items = [json.loads(item) for item in f]
    else:  # Need to create eval items by combining illustration items and criteria items
        with open(config["load_inputs_from_file"]) as f:
            illustration_items = [json.loads(item) for item in f]

        if config.get("select_subset", None):
            illustration_items = filter_items(illustration_items,
                                              select_subset=config["select_subset"])
            print("Filtered illustration items to {}".format(
                len(illustration_items)))

        criteria_by_group_id = {}
        group_id_key = config["group_criteria_by_key"]
        with open(config["load_criteria_from_file"]) as f:
            for item in f:
                item = json.loads(item)
                if config.get("writer_alias_prefixes", None) and not any(item["writer_alias"].startswith(prefix) for prefix in config["writer_alias_prefixes"]):
                    continue
                if config.get("writer_alias_suffixes", None) and not any(item["writer_alias"].endswith(suffix) for suffix in config["writer_alias_suffixes"]):
                    continue
                if item[group_id_key] not in criteria_by_group_id:
                    criteria_by_group_id[item[group_id_key]] = []
                criteria_by_group_id[item[group_id_key]].append(item)

        eval_items = []
        # An eval item is a pairing of an illustration with a criteria set
        for item in illustration_items:
            item["illustration_id"] = item.pop("id")
            if config.get("images_server", None):
                item["image"] = "{}{}{}".format(
                    config["images_server"],
                    "/" if not config["images_server"].endswith("/") else "",
                    item["file"])
            else:
                item["image"] = (os.path.join(config["save_outputs_to_folder"], "images", item["file"])
                                 if "file" in item else item["url"])
            if item[group_id_key] not in criteria_by_group_id:
                continue
            criteria_items = criteria_by_group_id[item[group_id_key]]
            for criteria_item in criteria_items:
                eval_item = {**dict(item),
                             "criteria_id": criteria_item["id"],
                             "criteria_textgen_id": criteria_item["textgen_id"],
                             "criteria": criteria_item["criteria"],
                             "n_criteria": criteria_item["n_criteria"]}
                eval_items.append(eval_item)

    failures = []
    for eval_item in tqdm(eval_items, desc="Evaluating images"):
        try:
            criteria2rating(illustration_id=eval_item["illustration_id"],
                            criteria_id=eval_item["criteria_id"],
                            criteria_textgen_id=eval_item.get(
                                "criteria_textgen_id", None),
                            criteria=eval_item["criteria"],
                            image_path=eval_item["image"],
                            story=eval_item["story"],
                            fragment=eval_item["fragment"])
        except Exception as e:
            if isinstance(e, KeyboardInterrupt):
                raise
            logging.error("Failed to evaluate image {}. Error: {}".format(
                eval_item["illustration_id"], e))
            failures.append(copy.deepcopy(eval_item))

    print("Failures:", failures)
    if failures:
        failures_file = os.path.join(
            config["save_outputs_to_folder"], "failed_criteria_based_eval_items_{}.jsonl".format(int(time.time())))
        with open(failures_file, "w") as f:
            f.write("\n".join([json.dumps(item, ensure_ascii=False)
                    for item in failures]))
        print("Saved {} failures to {}".format(len(failures), failures_file))
    print("Saved ratings to {}".format(config["save_outputs_to_folder"]))


if __name__ == "__main__":
    fire.Fire(main)
