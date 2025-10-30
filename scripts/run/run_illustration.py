import os
import sys
import json
import fire
import logging
import random
import time
from tqdm import tqdm
from jinja2 import Environment, StrictUndefined
sys.path.append(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.realpath(__file__)))))
from modules.pipeline import initialize, imggenprompt2images
from modules.analysis import create_illustration_index
from modules.utils import filter_items


def main(config,
         credentials="../credentials.json",
         logging_level="INFO"):

    logging.getLogger().setLevel(logging_level)
    random.seed(time.time())

    config_file = config
    config = initialize(config_file=config_file,
                        credentials_file=credentials)

    with open(config["load_inputs_from_file"]) as f:
        illustration_items = [json.loads(item) for item in f]

    if config.get("select_subset", None):
        illustration_items = filter_items(illustration_items,
                                          select_subset=config["select_subset"])
        print("Filtered illustration items to {}".format(len(illustration_items)))

    illustration_ids = [item["id"] for item in illustration_items]
    if config.get("select_n_random_inputs", None):
        random.shuffle(illustration_ids)
        illustration_ids = illustration_ids[:config["select_n_random_inputs"]]

    illustration_ids = set(illustration_ids)
    if config.get("select_alternative_prompts_for_n_inputs", None):
        # Given the fragments that have been selected in illustration_items,
        # select other prompts (e.g. captions) associated with these same fragments
        fragment_ids = set([item["fragment_id"]
                            for item in illustration_items if item["id"] in illustration_ids])
        alt_illustration_items_by_fragment = {}
        for item in illustration_items:
            if item["id"] in illustration_ids:
                continue
            if item["fragment_id"] in fragment_ids:
                alt_illustration_items_by_fragment[item["fragment_id"]] = []
            alt_illustration_items_by_fragment[item["fragment_id"]].append(
                illustration_item)

        alt_illustration_items = list(
            alt_illustration_items_by_fragment.values())
        random.shuffle(alt_illustration_items)
        alt_illustration_items = alt_illustration_items[:
                                                        config["select_alternative_prompts_for_n_inputs"]]
        for alt_items in alt_illustration_items:
            alt_item = random.choice(alt_items)
            illustration_ids.add(alt_item["id"])

    illustration_items = [item for item in illustration_items
                          if item["id"] in illustration_ids]

    failures = []
    for illustration_item in tqdm(illustration_items, desc="Generating images with {}".format(config["imggen_model"])):
        if config.get("rename_input_keys", None):
            for old_key, new_key in config["rename_input_keys"].items():
                illustration_item[new_key] = illustration_item.pop(old_key)
        illustration_item["condition"] = config.get("condition", None)
        if config.get("imggen_prompt_key", None):
            illustration_item["imggen_prompt_key"] = config["imggen_prompt_key"]
            illustration_item["imggen_prompt"] = illustration_item[config["imggen_prompt_key"]]
        else:
            assert "imggen_prompt_template" in config
            illustration_item["imggen_prompt_template"] = config["imggen_prompt_template"]
            rendered_prompt = Environment(undefined=StrictUndefined).from_string(
                config["imggen_prompt_template"]).render(**illustration_item)
            illustration_item["imggen_prompt"] = rendered_prompt
        try:
            imggenprompt2images(illustration_specs=illustration_item,
                                imggen_params=config.get("imggen_params", {}),
                                return_n_images=config.get("n_output_variants", 1))
        except Exception as e:
            if isinstance(e, KeyboardInterrupt):
                raise
            logging.error("Failed to generate images for {}. Error: {}".format(
                illustration_item, e))
            failures.append(illustration_item)

    print("Failures:", failures)
    if failures:
        failures_file = os.path.join(
            config["save_outputs_to_folder"], "failed_illustration_inputs_{}.jsonl".format(int(time.time())))
        with open(failures_file, "w") as f:
            f.write("\n".join([json.dumps(item, ensure_ascii=False)
                    for item in failures]))
        print("Saved failures to {}".format(failures_file))

    print("Saved generated images to {}".format(
        config["save_outputs_to_folder"]))


if __name__ == "__main__":
    fire.Fire(main)
