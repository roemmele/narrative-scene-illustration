import fire
import json
import numpy
import os
import sys
from sklearn.metrics import cohen_kappa_score
sys.path.append(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.realpath(__file__)))))
from modules.analysis import compute_uncertainty_weighted_kappa


def load_annotations(annotations_file, filter_imggen_models=["mj-6.1"]):
    with open(annotations_file, "r") as f:
        annotations = [json.loads(item) for item in f]
    if filter_imggen_models:
        annotations = [item for item in annotations
                       if not (item["illustration1"]["imggen_model"] in filter_imggen_models
                               or item["illustration2"]["imggen_model"] in filter_imggen_models)]
    return annotations


def compute_win_statistics_version2_data(annotations,
                                         illustrations_by_id,
                                         captions_by_id):
    win_statistics = {"image_generator": {}, "scene_description_type": {}}
    for annotation_item in annotations:
        illustration1 = illustrations_by_id[annotation_item["illustration1"]["id"]]
        illustration2 = illustrations_by_id[annotation_item["illustration2"]["id"]]

        if "diff_model" in annotation_item["pair_description"]:
            assert "diff_image_generator" in annotation_item["tags"]
            illustration1_image_generator = illustration1["imggen_model"]
            illustration2_image_generator = illustration2["imggen_model"]
            image_generator_pair = sorted(
                [(illustration1_image_generator, "illustration1"), (illustration2_image_generator, "illustration2")])
            image_generator_pair_key = "{}__vs__{}".format(
                *[image_generator for image_generator, _ in image_generator_pair])
            annotation_item["tags"].append(image_generator_pair_key)
            image_generator_name_lookup = {illustration_num: image_generator
                                           for image_generator, illustration_num in image_generator_pair}
            if image_generator_pair_key not in win_statistics["image_generator"]:
                win_statistics["image_generator"][image_generator_pair_key] = {"n_pairs": 0,
                                                                               "n_{}_wins".format(image_generator_pair[0][0]): 0,
                                                                               "n_{}_wins".format(image_generator_pair[1][0]): 0,
                                                                               "n_ties": 0}
            win_statistics["image_generator"][image_generator_pair_key]["n_pairs"] += 1

            for preference_key in annotation_item["annotator_preferences"].values():
                if preference_key in ("illustration1", "illustration2"):
                    preferred_image_generator = image_generator_name_lookup[preference_key]
                    win_statistics["image_generator"][image_generator_pair_key]["n_{}_wins".format(
                        preferred_image_generator)] += 1
                else:
                    win_statistics["image_generator"][image_generator_pair_key]["n_ties"] += 1

        if "diff_caption" in annotation_item["pair_description"]:
            # assert "diff_scene_captioner" in annotation_item["tags"]
            illustration1_caption = captions_by_id[illustration1["description_id"]]
            illustration1_caption_writer = illustration1_caption["writer_alias"]
            illustration2_caption = captions_by_id[illustration2["description_id"]]
            illustration2_caption_writer = illustration2_caption["writer_alias"]

            caption_writer_pair = sorted(
                [(illustration1_caption_writer, "illustration1"), (illustration2_caption_writer, "illustration2")])
            caption_writer_pair_key = "{}__vs__{}".format(
                *[writer for writer, _ in caption_writer_pair])
            caption_writer_lookup = {illustration_num: caption_writer
                                     for caption_writer, illustration_num in caption_writer_pair}
            annotation_item["tags"].append(caption_writer_pair_key)
            if caption_writer_pair_key not in win_statistics["scene_description_type"]:
                win_statistics["scene_description_type"][caption_writer_pair_key] = {"n_pairs": 0,
                                                                                     "n_{}_wins".format(caption_writer_pair[0][0]): 0,
                                                                                     "n_{}_wins".format(caption_writer_pair[1][0]): 0,
                                                                                     "n_ties": 0}
            win_statistics["scene_description_type"][caption_writer_pair_key]["n_pairs"] += 1
            for preference_key in annotation_item["annotator_preferences"].values():
                if preference_key in ("illustration1", "illustration2"):
                    preferred_caption_writer = caption_writer_lookup[preference_key]
                    win_statistics["scene_description_type"][caption_writer_pair_key]["n_{}_wins".format(
                        preferred_caption_writer)] += 1
                else:
                    win_statistics["scene_description_type"][caption_writer_pair_key]["n_ties"] += 1

    return win_statistics


def compute_win_statistics_version1_data(annotations,
                                         illustrations_by_id,
                                         captions_by_id):
    win_statistics = {"image_generator": {}, "scene_description_type": {}}
    for annotation_item in annotations:
        illustration1 = illustrations_by_id[annotation_item["illustration1"]["id"]]
        illustration2 = illustrations_by_id[annotation_item["illustration2"]["id"]]

        illustration1_image_generator = illustration1["imggen_model"]
        illustration2_image_generator = illustration2["imggen_model"]
        diff_image_generator = illustration1_image_generator != illustration2_image_generator
        if diff_image_generator:
            assert "diff_image_generator" in annotation_item["tags"]
            image_generator_pair = sorted(
                [(illustration1_image_generator, "illustration1"), (illustration2_image_generator, "illustration2")])
            image_generator_pair_key = "{}__vs__{}".format(
                *[image_generator for image_generator, _ in image_generator_pair])
            # annotation_item["tags"].append(image_generator_pair_key)
            image_generator_name_lookup = {illustration_num: name
                                           for name, illustration_num in image_generator_pair}
            if image_generator_pair_key not in win_statistics["image_generator"]:
                win_statistics["image_generator"][image_generator_pair_key] = {"n_pairs": 0,
                                                                               "n_{}_wins".format(image_generator_pair[0][0]): 0,
                                                                               "n_{}_wins".format(image_generator_pair[1][0]): 0,
                                                                               "n_ties": 0}
            win_statistics["image_generator"][image_generator_pair_key]["n_pairs"] += 1

            for preference_key in annotation_item["annotator_preferences"].values():
                if preference_key in ("illustration1", "illustration2"):
                    preferred_image_generator = image_generator_name_lookup[preference_key]
                    win_statistics["image_generator"][image_generator_pair_key]["n_{}_wins".format(
                        preferred_image_generator)] += 1
                else:
                    win_statistics["image_generator"][image_generator_pair_key]["n_ties"] += 1

        illustration1_scene_desc_type = illustration1.get(
            "description_type", illustration1.get("scene_description_type"))
        illustration2_scene_desc_type = illustration2.get(
            "description_type", illustration2.get("scene_description_type"))
        diff_scene_desc_type = illustration1_scene_desc_type != illustration2_scene_desc_type
        if diff_scene_desc_type:
            # assert "diff_scene_description_type" in annotation_item["tags"]
            for level in ["scene_desc_only", "scene_desc_plus_image_generator"]:
                scene_desc_type_pair = sorted(
                    [(illustration1_scene_desc_type, "illustration1"), (illustration2_scene_desc_type, "illustration2")])
                scene_desc_type_pair_key = "{}__vs__{}".format(
                    *[scene_desc_type for scene_desc_type, _ in scene_desc_type_pair])
                if level == "scene_desc_plus_image_generator":
                    scene_desc_type_pair_key += "_{}".format(
                        "diff_image_generator" if diff_image_generator else "same_image_generator")
                    if not diff_image_generator:
                        scene_desc_type_pair_key += "_{}".format(
                            illustration1_image_generator)
                # annotation_item["tags"].append(scene_desc_type_pair_key)
                scene_desc_type_lookup = {illustration_num: scene_desc_type
                                          for scene_desc_type, illustration_num in scene_desc_type_pair}
                if scene_desc_type_pair_key not in win_statistics["scene_description_type"]:
                    win_statistics["scene_description_type"][scene_desc_type_pair_key] = {"n_pairs": 0,
                                                                                          "n_{}_wins".format(scene_desc_type_pair[0][0]): 0,
                                                                                          "n_{}_wins".format(scene_desc_type_pair[1][0]): 0,
                                                                                          "n_ties": 0}
                win_statistics["scene_description_type"][scene_desc_type_pair_key]["n_pairs"] += 1

                for preference_key in annotation_item["annotator_preferences"].values():
                    if preference_key in ("illustration1", "illustration2"):
                        preferred_scene_desc_type = scene_desc_type_lookup[preference_key]
                        win_statistics["scene_description_type"][scene_desc_type_pair_key]["n_{}_wins".format(
                            preferred_scene_desc_type)] += 1
                    else:
                        win_statistics["scene_description_type"][scene_desc_type_pair_key]["n_ties"] += 1

    return win_statistics


def summarize_win_statistics(win_statistics):
    for category in win_statistics:
        for pair_key in win_statistics[category]:
            outcomes = {outcome_type: outcome for outcome_type, outcome
                        in win_statistics[category][pair_key].items() if not outcome_type.endswith("_pairs")}
            total_responses = int(sum(outcomes.values()))
            win_types = list(outcomes.keys())
            max_win_type = max(
                win_types, key=lambda x: win_statistics[category][pair_key][x])
            win_statistics[category][pair_key]["n_total_responses"] = total_responses
            for win_type in win_types:
                percent_key = "percent_" + "_".join(win_type.split("_")[1:])
                win_statistics[category][pair_key][percent_key] = win_statistics[category][pair_key][win_type] / total_responses
                if win_type == max_win_type:
                    win_statistics[category][pair_key]["p_value_for_{}".format(win_type)] = compute_p_value_for_win_statistics(
                        n_wins=win_statistics[category][pair_key][win_type],
                        n_ties=win_statistics[category][pair_key]["n_ties"],
                        n_trials=win_statistics[category][pair_key]["n_total_responses"])
            assert win_statistics[category][pair_key]["n_pairs"] == total_responses / 2
    return win_statistics


def compute_p_value_for_win_statistics(n_wins, n_ties, n_trials, n_random_trials=100000, random_seed=42):
    numpy.random.seed(random_seed)
    p_tie = n_ties / n_trials
    p_not_tie = 1 - p_tie
    random_n_wins = numpy.random.binomial(
        n_trials, p_not_tie / 2, n_random_trials)
    n_trials_where_random_wins_exceed_n_wins = numpy.sum(
        random_n_wins >= n_wins)
    p_value = (n_trials_where_random_wins_exceed_n_wins /
               n_random_trials).item()
    return p_value


def add_tags(annotations, captions_by_id, data_version):
    for annotation_item in annotations:
        old_tags = annotation_item.get("tags", [])
        annotation_item["tags"] = []
        illustration1 = annotation_item["illustration1"]
        illustration2 = annotation_item["illustration2"]

        diff_image_generator = illustration1["imggen_model"] != illustration2["imggen_model"]
        if diff_image_generator:
            annotation_item["tags"].append("diff_image_generator")
            image_generator_pair = sorted(
                [(illustration1["imggen_model"], "illustration1"), (illustration2["imggen_model"], "illustration2")])
            image_generator_pair_key = "{}__vs__{}".format(
                *[image_generator for image_generator, _ in image_generator_pair])
            annotation_item["tags"].append(image_generator_pair_key)

        diff_scene_description_type = illustration1["description_type"] != illustration2["description_type"]
        if diff_scene_description_type or data_version == 2:
            # , "scene_desc_plus_image_generator"]:
            for level in ["scene_desc_only"]:
                if data_version == 1:
                    scene_desc_type_pair = sorted(
                        [(illustration1["description_type"], "illustration1"), (illustration2["description_type"], "illustration2")])
                    scene_desc_type_pair_key = "{}__vs__{}".format(
                        *[scene_desc_type for scene_desc_type, _ in scene_desc_type_pair])
                    annotation_item["tags"].append(scene_desc_type_pair_key)
                else:
                    scene_desc_type_pair = sorted(
                        [(captions_by_id[illustration1["description_id"]]["writer_alias"], "illustration1"),
                         (captions_by_id[illustration2["description_id"]]["writer_alias"], "illustration2")])
                    if scene_desc_type_pair[0][0] != scene_desc_type_pair[1][0]:
                        annotation_item["tags"].append(
                            "diff_scene_description_type")
                        scene_desc_type_pair_key = "{}__vs__{}".format(
                            *[scene_desc_type for scene_desc_type, _ in scene_desc_type_pair])
                        annotation_item["tags"].append(
                            scene_desc_type_pair_key)
                # if level == "scene_desc_plus_image_generator":
                #     scene_desc_type_pair_key += "_{}".format(
                #         "diff_image_generator" if diff_image_generator else "same_image_generator")
                #     if not diff_image_generator:
                #         scene_desc_type_pair_key += "_{}".format(
                #             illustration1["imggen_model"])

        elif "diff_scene_captioner" in old_tags:
            annotation_item["tags"].append("diff_scene_captioner")
    return annotations


def compute_agreement(annotations):
    preference_map = {"no-preference": 0,
                      "illustration1": 1,
                      "illustration2": 2}
    responses_by_tag = {"overall": [], "items_without_uncertainty": []}
    for annotation_item in annotations:
        if len(annotation_item["annotator_preferences"]) == 1:
            continue
        assert len(annotation_item["annotator_preferences"]) == 2
        item_responses = numpy.array([preference_map[preference]
                                      for preference in annotation_item["annotator_preferences"].values()])
        for tag in annotation_item["tags"]:
            if tag not in responses_by_tag:
                responses_by_tag[tag] = []
            responses_by_tag[tag].append(item_responses)
        responses_by_tag["overall"].append(item_responses)
        if item_responses[0] != 0 and item_responses[1] != 0:
            responses_by_tag["items_without_uncertainty"].append(
                item_responses)

    results = {}
    for tag in responses_by_tag:
        results[tag] = {}
        responses = numpy.array(responses_by_tag[tag])
        results[tag]["n_items"] = len(responses)
        if tag == "items_without_uncertainty":
            results[tag]["kappa_score"] = cohen_kappa_score(
                responses[:, 0], responses[:, 1]).item()
        else:
            results[tag]["uncertainty_weighted_kappa_score"] = compute_uncertainty_weighted_kappa(
                responses[:, 0], responses[:, 1]).item()
        results[tag]["n_items_with_perfect_agreement"] = (
            responses[:, 0] == responses[:, 1]).sum().item()
        results[tag]["%_items_with_perfect_agreement"] = (results[tag]["n_items_with_perfect_agreement"] /
                                                          results[tag]["n_items"])

    return results


def get_rater_report(annotations):
    rater_counts = {}
    for annotation_item in annotations:
        for rater in annotation_item["annotator_preferences"]:
            if rater not in rater_counts:
                rater_counts[rater] = 0
            rater_counts[rater] += 1
    report = {"n_raters": len(rater_counts),
              "n_ratings": sum(rater_counts.values()),
              "n_unique_items": len(annotations),
              "min_items_per_rater": min(rater_counts.values()),
              "max_items_per_rater": max(rater_counts.values()),
              "median_items_per_rater": numpy.median(list(rater_counts.values())),
              "mean_items_per_rater": numpy.mean(list(rater_counts.values()))}
    return report


def get_illustration_report(annotations,
                            captions_by_id,
                            data_version):
    counter = {"unique_illustrations": set(),
               "unique_illustrations_by_image_generator": {},
               "unique_illustrations_by_scene_description_type": {}}

    for annotation_item in annotations:
        illustration1_id = annotation_item["illustration1"]["id"]
        illustration2_id = annotation_item["illustration2"]["id"]
        counter["unique_illustrations"].add(illustration1_id)
        counter["unique_illustrations"].add(illustration2_id)

        illustration1_image_generator = annotation_item["illustration1"]["imggen_model"]
        illustration2_image_generator = annotation_item["illustration2"]["imggen_model"]
        if illustration1_image_generator not in counter["unique_illustrations_by_image_generator"]:
            counter["unique_illustrations_by_image_generator"][illustration1_image_generator] = set()
        if illustration2_image_generator not in counter["unique_illustrations_by_image_generator"]:
            counter["unique_illustrations_by_image_generator"][illustration2_image_generator] = set()
        counter["unique_illustrations_by_image_generator"][illustration1_image_generator].add(
            illustration1_id)
        counter["unique_illustrations_by_image_generator"][illustration2_image_generator].add(
            illustration2_id)

        illustration1_scene_description_type = annotation_item[
            "illustration1"].get("scene_description_type", annotation_item["illustration1"].get("description_type"))
        illustration2_scene_description_type = annotation_item[
            "illustration2"].get("scene_description_type", annotation_item["illustration2"].get("description_type"))
        if data_version == 2:
            illustration1_scene_description_type += "_" + captions_by_id[annotation_item["illustration1"]
                                                                         ["description_id"]]["writer_alias"]
            illustration2_scene_description_type += "_" + captions_by_id[annotation_item["illustration2"]
                                                                         ["description_id"]]["writer_alias"]
        if illustration1_scene_description_type not in counter["unique_illustrations_by_scene_description_type"]:
            counter["unique_illustrations_by_scene_description_type"][illustration1_scene_description_type] = set()
        if illustration2_scene_description_type not in counter["unique_illustrations_by_scene_description_type"]:
            counter["unique_illustrations_by_scene_description_type"][illustration2_scene_description_type] = set()
        counter["unique_illustrations_by_scene_description_type"][illustration1_scene_description_type].add(
            illustration1_id)
        counter["unique_illustrations_by_scene_description_type"][illustration2_scene_description_type].add(
            illustration2_id)

    report = {}
    for key, value in counter.items():
        if type(value) == set:
            report[key] = len(value)
        else:
            report[key] = {k: len(v) for k, v in value.items()}

    return report


def main(illustrations_file,
         annotations_file,
         captions_file=None,
         data_version=None,
         filter_imggen_models=None):

    annotations = load_annotations(
        annotations_file, filter_imggen_models=filter_imggen_models)

    if captions_file:
        with open(captions_file, "r") as f:
            captions_by_id = {item["id"]: item for item
                              in [json.loads(item) for item in f]}
    else:
        captions_by_id = None

    annotations = add_tags(annotations, captions_by_id, data_version)

    with open(illustrations_file, "r") as f:
        illustrations_by_id = {item["id"]: item for item
                               in [json.loads(item) for item in f]}

    rater_report = get_rater_report(annotations)
    print(json.dumps({"RATER REPORT": rater_report}, indent=4))

    results = compute_agreement(annotations)
    print(json.dumps({"INTER-ANNOTATOR AGREEMENT": results}, indent=4))

    if data_version in (1, 2):

        illustration_report = get_illustration_report(annotations,
                                                      captions_by_id,
                                                      data_version)
        print(json.dumps(
            {"ILLUSTRATION REPORT": illustration_report}, indent=4))

        if data_version == 1:
            win_statistics = compute_win_statistics_version1_data(
                annotations, illustrations_by_id, captions_by_id)
        elif data_version == 2:
            win_statistics = compute_win_statistics_version2_data(
                annotations, illustrations_by_id, captions_by_id)

        win_statistics = summarize_win_statistics(win_statistics)
        print(json.dumps({"WIN STATISTICS": win_statistics}, indent=4))


if __name__ == "__main__":
    fire.Fire(main)
