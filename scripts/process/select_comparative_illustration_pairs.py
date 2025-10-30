import fire
import os
import json
import random
import itertools
import uuid
import pandas


def main(items,
         data_version,
         output_filepath,
         exclude_story_ids=None,
         exclude_illustration_ids=None,
         version2_sample_ratios={"same_model_diff_caption": 1,
                                 "diff_model_same_caption": 1,
                                 "diff_model_diff_caption": 1},
         random_seed=42):
    random.seed(random_seed)

    items_filepath = items
    with open(items_filepath) as f:
        items = pandas.DataFrame([json.loads(item) for item in f])

    if exclude_story_ids is not None:
        exclude_story_ids_filepath = exclude_story_ids
        with open(exclude_story_ids_filepath) as f:
            exclude_story_ids = set([line.strip() for line in f])
    if exclude_illustration_ids is not None:
        exclude_illustration_ids_filepath = exclude_illustration_ids
        with open(exclude_illustration_ids_filepath) as f:
            exclude_illustration_ids = set([line.strip() for line in f])

    data_version = str(data_version)
    if data_version == "2":
        pairs = select_pairs_for_version2_data(
            items=items,
            sample_ratios=version2_sample_ratios,
            exclude_story_ids=exclude_story_ids,
            exclude_illustration_ids=exclude_illustration_ids)
    elif data_version == "1b":
        pairs = select_pairs_for_version1b_data(
            items=items,
            exclude_story_ids=exclude_story_ids,
            exclude_illustration_ids=exclude_illustration_ids)
    elif data_version == "1c":
        pairs = select_pairs_for_version1c_data(
            items=items,
            exclude_story_ids=exclude_story_ids,
            exclude_illustration_ids=exclude_illustration_ids)
    else:
        assert False, f"Unknown data version: {data_version}"

    random.shuffle(pairs)

    with open(output_filepath, "w") as f:
        f.write("\n".join([json.dumps(pair, ensure_ascii=False)
                for pair in pairs]))
    print(f"Wrote {len(pairs)} pairs to {output_filepath}")


def select_pairs_for_version1b_data(items,
                                    exclude_story_ids=None,
                                    exclude_illustration_ids=None):
    pairs = []
    for idxs in items.groupby("fragment_id").groups.values():
        selected_items = items.loc[idxs]
        fragment_item = selected_items.iloc[0][["story_id", "story", "position",
                                                "fragment_id", "fragment"]].to_dict()
        if exclude_story_ids and fragment_item["story_id"] in exclude_story_ids:
            print(
                f"Skipping fragment {fragment_item['fragment_id']} because story {fragment_item['story_id']} is in exclude_story_ids")
            continue
        selected_illustrations = selected_items[["id", "caption_id", "caption", "imggen_prompt_key", "imggen_prompt_template",
                                                 "imggen_id", "imggen_model", "url", "file", "condition"]].to_dict(orient="records")
        if len(selected_illustrations) == 1:
            print(
                f"Skipping fragment {fragment_item['fragment_id']} because it has only one illustration")
            continue
        random.shuffle(selected_illustrations)
        for illustration1, illustration2 in itertools.combinations(selected_illustrations, 2):
            if exclude_illustration_ids and (illustration1["id"] in exclude_illustration_ids or illustration2["id"] in exclude_illustration_ids):
                print(
                    f"Skipping pair {illustration1['id']} and {illustration2['id']} because at least one is in exclude_illustration_ids")
                continue
            pair = {"id": str(uuid.uuid4()),
                    **dict(fragment_item),
                    "illustration1": illustration1,
                    "illustration2": illustration2}

            if "context-no-caption" in illustration1["condition"]:
                illustration1_caption_status = "context-no-caption"
            elif "no-caption" in illustration1["condition"]:
                illustration1_caption_status = "no-caption"
            else:
                illustration1_caption_status = "caption"

            if "context-no-caption" in illustration2["condition"]:
                illustration2_caption_status = "context-no-caption"
            elif "no-caption" in illustration2["condition"]:
                illustration2_caption_status = "no-caption"
            else:
                illustration2_caption_status = "caption"

            if illustration1_caption_status != illustration2_caption_status:
                if illustration1["imggen_model"] != illustration2["imggen_model"]:
                    continue
                pairs.append(pair)
            else:
                continue

    return pairs


def select_pairs_for_version1c_data(items,
                                    exclude_story_ids=None,
                                    exclude_illustration_ids=None):
    pairs = []
    for idxs in items.groupby("fragment_id").groups.values():
        selected_items = items.loc[idxs]
        fragment_item = selected_items.iloc[0][["story_id", "story", "position",
                                                "fragment_id", "fragment"]].to_dict()
        if exclude_story_ids and fragment_item["story_id"] in exclude_story_ids:
            print(
                f"Skipping fragment {fragment_item['fragment_id']} because story {fragment_item['story_id']} is in exclude_story_ids")
            continue
        selected_illustrations = selected_items[[col for col in selected_items.columns
                                                 if col not in fragment_item]].to_dict(orient="records")
        if exclude_illustration_ids:
            selected_illustrations = selected_illustrations[~selected_illustrations['id'].isin(
                exclude_illustration_ids)]
        if len(selected_illustrations) == 1:
            print(
                f"Skipping fragment {fragment_item['fragment_id']} because it has only one illustration")
            continue
        random.shuffle(selected_illustrations)

        for illustration1, illustration2 in itertools.combinations(selected_illustrations, 2):
            illustration1_description_type = illustration1["description_type"]
            illustration2_description_type = illustration2["description_type"]
            if not "revised-fragment" in [illustration1_description_type, illustration2_description_type]:
                continue
            if not "caption" in [illustration1_description_type, illustration2_description_type]:
                continue
            if illustration1["imggen_model"] != illustration2["imggen_model"]:
                continue

            pair = {"id": str(uuid.uuid4()),
                    **dict(fragment_item),
                    "illustration1": illustration1,
                    "illustration2": illustration2}
            pairs.append(pair)

    return pairs


def select_pairs_for_version2_data(items,
                                   sample_ratios,
                                   exclude_story_ids=None,
                                   exclude_illustration_ids=None):

    pairs = {"same_model_diff_caption": [],
             "diff_model_same_caption": [],
             "diff_model_diff_caption": []}
    for idxs in items.groupby("fragment_id").groups.values():
        selected_items = items.loc[idxs]
        fragment_item = selected_items.iloc[0][["story_id", "story", "position",
                                                "fragment_id", "fragment"]].to_dict()
        if exclude_story_ids and fragment_item["story_id"] in exclude_story_ids:
            print(
                f"Skipping fragment {fragment_item['fragment_id']} because story {fragment_item['story_id']} is in exclude_story_ids")
            continue
        selected_illustrations = selected_items[["id", "caption_id", "caption", "imggen_prompt_key",
                                                 "imggen_id", "imggen_model", "url", "file"]].to_dict(orient="records")
        if len(selected_illustrations) == 1:
            print(
                f"Skipping fragment {fragment_item['fragment_id']} because it has only one illustration")
            continue
        random.shuffle(selected_illustrations)
        for illustration1, illustration2 in itertools.combinations(selected_illustrations, 2):
            if exclude_illustration_ids and (illustration1["id"] in exclude_illustration_ids or illustration2["id"] in exclude_illustration_ids):
                print(
                    f"Skipping pair {illustration1['id']} and {illustration2['id']} because at least one is in exclude_illustration_ids")
                continue
            pair = {"id": str(uuid.uuid4()),
                    **dict(fragment_item),
                    "illustration1": illustration1,
                    "illustration2": illustration2}
            if illustration1["caption_id"] == illustration2["caption_id"]:
                assert illustration1["imggen_model"] != illustration2["imggen_model"]
                pair["pair_description"] = "diff_model_same_caption"
                pairs["diff_model_same_caption"].append(pair)
            elif illustration1["imggen_model"] == illustration2["imggen_model"]:
                assert illustration1["caption_id"] != illustration2["caption_id"]
                pair["pair_description"] = "same_model_diff_caption"
                pairs["same_model_diff_caption"].append(pair)
            else:
                pair["pair_description"] = "diff_model_diff_caption"
                pairs["diff_model_diff_caption"].append(pair)

    assert any([ratio == 1 for ratio in sample_ratios.values()])
    n_for_min_sample_category = min([len(pairs[category])
                                     for category in pairs])
    adjusted_n_per_sample_category = {category: n_for_min_sample_category * sample_ratios[category]
                                      for category in sample_ratios}
    pairs = {category: random.sample(pairs[category], adjusted_n_per_sample_category[category])
             for category in pairs}
    print("# pairs per category:", adjusted_n_per_sample_category)
    pairs = [pair for pairs in pairs.values() for pair in pairs]
    return pairs


if __name__ == "__main__":
    fire.Fire(main)
