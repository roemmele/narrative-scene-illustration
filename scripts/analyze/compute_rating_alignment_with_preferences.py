import fire
import json
import os
import numpy
import sys
from sklearn.metrics import cohen_kappa_score
from itertools import combinations
sys.path.append(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.realpath(__file__)))))
from modules.visualization import display_illustrations
from modules.analysis import compute_evallm_agreement_metric


def load_criteria_writer_lookup(filepath, writer_suffixes=None):
    criteria_writer_lookup = {}
    with open(filepath, "r") as f:
        for line in f:
            item = json.loads(line)
            if writer_suffixes and not any(item["writer_alias"].endswith(suffix) for suffix in writer_suffixes):
                continue
            criteria_writer_lookup[item["id"]] = item["writer_alias"]
    return criteria_writer_lookup


def fix_mismatched_criteria_response(criteria, criteria_response):
    if not len(criteria) > len(criteria_response):
        print("Warning: criteria response is longer than criteria, will truncate to be same length as criteria")
        criteria_response = criteria_response[:len(criteria)]
    else:
        assert len(criteria) > len(criteria_response)
        print("Warning: criteria response is shorter than criteria, will expand to be same length as criteria")
        n_missing_responses = len(criteria) - len(criteria_response)
        for i in range(-n_missing_responses, 0):
            criteria_response.append(criteria[i])
    assert len(criteria) == len(criteria_response)
    return criteria_response


def load_ratings_lookup(filepath,
                        criteria_writer_lookup,
                        rater_suffixes=None):
    ratings_lookup = {}
    mismatched_criteria_lengths = {}
    with open(filepath, "r") as f:
        for line in f:
            item = json.loads(line)
            if rater_suffixes and not any(item["rater_alias"].endswith(suffix) for suffix in rater_suffixes):
                continue
            illustr_id = item["illustration_id"]
            if item["criteria_id"]:
                if item["criteria_id"] not in criteria_writer_lookup:
                    continue
                writer_alias = criteria_writer_lookup[item["criteria_id"]]
            else:
                writer_alias = "null"
            if writer_alias not in ratings_lookup:
                ratings_lookup[writer_alias] = {}
            rater_alias = "{}{}{}".format(
                item["rater_alias"], "_" if item["data_tags"] else "", "_".join(item["data_tags"]))
            if illustr_id not in ratings_lookup[writer_alias]:
                ratings_lookup[writer_alias][illustr_id] = {}
            if item["criteria_response"] != None and len(item["criteria"]) != len(item["criteria_response"]):
                item["criteria_response"] = fix_mismatched_criteria_response(
                    criteria=item["criteria"], criteria_response=item["criteria_response"])
            ratings_lookup[writer_alias][illustr_id][rater_alias] = {"score": item["score"],
                                                                     "criteria": item["criteria"],
                                                                     "criteria_response": item["criteria_response"]}
    return ratings_lookup


def add_ratings_for_aggregated_writers(ratings_lookup,
                                       writer_aliases_to_aggregate):
    if all(writer_alias in ratings_lookup for writer_alias in writer_aliases_to_aggregate):
        for alias_subset_size in range(2, len(writer_aliases_to_aggregate) + 1):
            for alias_subset in combinations(writer_aliases_to_aggregate, alias_subset_size):
                aggregated_alias = "AGGREGATED" + \
                    "".join(["_{}".format(alias)
                            for alias in alias_subset])
                ratings_lookup[aggregated_alias] = {}
                for writer_alias in alias_subset:
                    for illustr_id in ratings_lookup[writer_alias]:
                        if illustr_id not in ratings_lookup[aggregated_alias]:
                            ratings_lookup[aggregated_alias][illustr_id] = {}
                        for rater_alias in ratings_lookup[writer_alias][illustr_id]:
                            if rater_alias not in ratings_lookup[aggregated_alias][illustr_id]:
                                ratings_lookup[aggregated_alias][illustr_id][rater_alias] = {
                                    "score": 0.0, "criteria": [], "criteria_response": []}
                            ratings_lookup[aggregated_alias][illustr_id][rater_alias][
                                "score"] += ratings_lookup[writer_alias][illustr_id][rater_alias]["score"]
                            ratings_lookup[aggregated_alias][illustr_id][rater_alias][
                                "criteria"] += ratings_lookup[writer_alias][illustr_id][rater_alias]["criteria"]
                            if ratings_lookup[writer_alias][illustr_id][rater_alias]["criteria_response"] != None:
                                ratings_lookup[aggregated_alias][illustr_id][rater_alias][
                                    "criteria_response"] += ratings_lookup[writer_alias][illustr_id][rater_alias]["criteria_response"]
    return ratings_lookup


def load_human_preferences(filepath, filter_imggen_models=["mj-6.1"]):
    with open(filepath, "r") as f:
        items = [json.loads(line) for line in f]
    if filter_imggen_models:
        items = [item for item in items
                 if not (item["illustration1"]["imggen_model"] in filter_imggen_models
                         or item["illustration2"]["imggen_model"] in filter_imggen_models)]
    return items


def merge_direct_llm_preferences(filepath, preferences):
    direct_preference_lookup = {}
    with open(filepath, "r") as f:
        for line in f:
            item = json.loads(line)
            id_pair = (item["illustration1_id"], item["illustration2_id"],)
            if id_pair not in direct_preference_lookup:
                direct_preference_lookup[id_pair] = {}
            rater_alias = "{}{}{}".format(
                item["rater_alias"], "_" if item["data_tags"] else "", "_".join(item["data_tags"]))
            direct_preference_lookup[id_pair][rater_alias] = item["preference"] if item["preference"] else "no-preference"
    for item in preferences:
        id_pair = (item["illustration1"]["id"], item["illustration2"]["id"],)
        if id_pair in direct_preference_lookup:
            item["llm_rater_preferences"] = {"CRITERIA_WRITER:null": {rater_alias: direct_preference_lookup[id_pair][rater_alias]
                                                                      for rater_alias in direct_preference_lookup[id_pair]}}
    return preferences


def merge_ratings_based_preferences(preferences, ratings_lookup):
    for item in preferences:
        illustration1 = item["illustration1"]
        illustration2 = item["illustration2"]
        if "llm_rater_preferences" not in item:
            item["llm_rater_preferences"] = {}
        for writer_alias in ratings_lookup:
            if writer_alias not in item["llm_rater_preferences"]:
                item["llm_rater_preferences"][writer_alias] = {}
            if illustration1["id"] not in ratings_lookup[writer_alias] or illustration2["id"] not in ratings_lookup[writer_alias]:
                continue
            illustration1_ratings = ratings_lookup[writer_alias][illustration1["id"]]
            illustration2_ratings = ratings_lookup[writer_alias][illustration2["id"]]
            common_raters = set(illustration1_ratings.keys()).intersection(
                set(illustration2_ratings.keys()))
            for rater_alias in common_raters:
                illustration1_score = illustration1_ratings[rater_alias]["score"]
                illustration2_score = illustration2_ratings[rater_alias]["score"]
                if illustration1_score > illustration2_score:
                    item["llm_rater_preferences"][writer_alias][rater_alias] = "illustration1"
                elif illustration1_score < illustration2_score:
                    item["llm_rater_preferences"][writer_alias][rater_alias] = "illustration2"
                else:
                    item["llm_rater_preferences"][writer_alias][rater_alias] = "no-preference"
    return preferences


def compute_agreement(preferences,
                      rater_suffixes,
                      prefix="ALL",
                      consensus_items_only=True):

    preference_map = {"no-preference": 0,
                      "illustration1": 1,
                      "illustration2": 2}
    llm_ratings = {}
    human_ratings = {}
    illustration_ids = {}
    for item_id, item in enumerate(preferences):
        illustration_ids[item_id] = (
            item["illustration1"]["id"], item["illustration2"]["id"])
        llm_rater_preferences = item["llm_rater_preferences"]
        human_rater_preferences = item["annotator_preferences"]
        human_ratings[item_id] = [preference_map[preference]
                                  for preference in human_rater_preferences.values()]
        for writer_alias in llm_rater_preferences:
            if writer_alias not in llm_ratings:
                llm_ratings[writer_alias] = {}
            for rater_alias, llm_preference in llm_rater_preferences[writer_alias].items():
                if rater_alias not in llm_ratings[writer_alias]:
                    llm_ratings[writer_alias][rater_alias] = {}
                llm_ratings[writer_alias][rater_alias][item_id] = preference_map[llm_preference]
    agreement_statuses_for_human_ratings = {item_id: True if (len(ratings) > 1 and len(set(ratings)) == 1) else False
                                            for item_id, ratings in human_ratings.items()}
    human_ratings_where_humans_agree = {
        item_id: human_ratings[item_id] for item_id in human_ratings if agreement_statuses_for_human_ratings[item_id]}
    results = {"items_where_humans_agree": {}}
    if not consensus_items_only:
        results["overall"] = {}
    for writer_alias in llm_ratings:
        results["items_where_humans_agree"][writer_alias] = {}
        if not consensus_items_only:
            results["overall"][writer_alias] = {}
        for rater_alias in llm_ratings[writer_alias]:
            selected_llm_ratings = llm_ratings[writer_alias][rater_alias]

            if not consensus_items_only:
                evallm_agreement_score = compute_evallm_agreement_metric(
                    human_labels=[human_ratings[item_id]
                                  for item_id in selected_llm_ratings],
                    llm_labels=[selected_llm_ratings[item_id] for item_id in selected_llm_ratings])
                kappa_agreement_scores = []
                for human_annotator_idx in [0, 1]:
                    annotator_idx_presence_by_item_id = {item_id: True if len(human_ratings[item_id]) > human_annotator_idx else False
                                                         for item_id in selected_llm_ratings}
                    human_labels = []
                    llm_labels = []
                    for item_id in selected_llm_ratings:
                        item_has_annotator_idx = annotator_idx_presence_by_item_id[item_id]
                        if item_has_annotator_idx:
                            human_labels.append(
                                human_ratings[item_id][human_annotator_idx])
                            llm_labels.append(selected_llm_ratings[item_id])
                    kappa_score = cohen_kappa_score(
                        human_labels, llm_labels).item()
                    kappa_agreement_scores.append(kappa_score)

                results["overall"][writer_alias][rater_alias] = {"n_items": len(selected_llm_ratings),
                                                                 "evallm_agreement_score": evallm_agreement_score,
                                                                 "kappa_agreement_with_humans_scores": kappa_agreement_scores}

            selected_llm_ratings_where_humans_agree = {item_id: selected_llm_ratings[item_id] for item_id in selected_llm_ratings
                                                       if agreement_statuses_for_human_ratings[item_id]}
            selected_illustration_ids_where_humans_agree = set([illustr_id for item_id in selected_llm_ratings_where_humans_agree
                                                                for illustr_id in illustration_ids[item_id]])
            human_selections = numpy.array([human_ratings_where_humans_agree[item_id][0]
                                           for item_id in selected_llm_ratings_where_humans_agree])
            llm_selections = numpy.array([selected_llm_ratings_where_humans_agree[item_id]
                                         for item_id in selected_llm_ratings_where_humans_agree])
            n_correct_selections = numpy.sum(
                human_selections == llm_selections).item()
            baseline_accuracy = numpy.mean(human_selections == 2).item()
            accuracy = numpy.mean(human_selections == llm_selections).item()
            results["items_where_humans_agree"][writer_alias][rater_alias] = {"n_illustrations": len(selected_illustration_ids_where_humans_agree),
                                                                              "n_items": len(selected_llm_ratings_where_humans_agree),
                                                                              "n_correct_items": n_correct_selections,
                                                                              "accuracy": accuracy,
                                                                              "baseline_accuracy": baseline_accuracy}
        for rater_suffix in rater_suffixes:
            n_items_across_raters = sum([rater_result["n_items"] for rater_als, rater_result
                                         in results["items_where_humans_agree"][writer_alias].items() if (rater_suffix in rater_als and not rater_als.startswith("AVG"))])
            n_correct_items_across_raters = sum([rater_result["n_correct_items"] for rater_als, rater_result
                                                 in results["items_where_humans_agree"][writer_alias].items() if (rater_suffix in rater_als and not rater_als.startswith("AVG"))])
            if n_items_across_raters > 0:
                results["items_where_humans_agree"][writer_alias]["AVG_ACROSS_{}".format(
                    rater_suffix)] = {"n_items": n_items_across_raters,
                                      "n_correct_items": n_correct_items_across_raters,
                                      "accuracy": n_correct_items_across_raters / n_items_across_raters}
    results = {"{}_{}".format(
        prefix, results_type): results_vals for results_type, results_vals in results.items()}
    return results


def compute_rater_performance_across_writers(results):
    rater_results = {}
    for writer_alias in results:
        for rater_alias in results[writer_alias]:
            if rater_alias.startswith("AVG"):
                continue
            if rater_alias not in rater_results:
                rater_results[rater_alias] = {
                    "n_items": 0, "n_correct_items": 0}
            rater_results[rater_alias]["n_items"] += results[writer_alias][rater_alias]["n_items"]
            rater_results[rater_alias]["n_correct_items"] += results[writer_alias][rater_alias]["n_correct_items"]
    for rater_alias in rater_results:
        rater_results[rater_alias]["accuracy"] = rater_results[rater_alias]["n_correct_items"] / \
            rater_results[rater_alias]["n_items"]
    return rater_results


def main(folder,
         writer_suffixes=[
             "criteria-generation-for-fragment-illustration-evaluation-1-exemplar-no-history-dynamic-length-necessity-atomicity-flexibility-improved-exemplar-with-atomicity-emphasis-updated"],
         rater_suffixes=[
             "fragment-illustration-evaluation-criteria-based-1-exemplars-no-image-responses-only-include-maybe-updated-exemplar",
             "fragment-illustration-evaluation-no-criteria-half-points-baseline-1-exemplar-without-image-no-preamble"],
         writer_aliases_to_aggregate=[],
         #  writer_aliases_to_aggregate=["gpt-4o-2024-05-13_criteria-generation-for-fragment-illustration-evaluation-1-exemplar-no-history-dynamic-length-necessity-atomicity-flexibility-improved-exemplar-with-atomicity-emphasis-updated",
         #                               "meta/meta-llama-3.1-405b-instruct_criteria-generation-for-fragment-illustration-evaluation-1-exemplar-no-history-dynamic-length-necessity-atomicity-flexibility-improved-exemplar-with-atomicity-emphasis-updated",
         #                               "claude-3-5-sonnet-20240620_criteria-generation-for-fragment-illustration-evaluation-1-exemplar-no-history-dynamic-length-necessity-atomicity-flexibility-improved-exemplar-with-atomicity-emphasis-updated"],
         consensus_items_only=True,
         save_vis_to=None,
         filter_imggen_models=None,
         apply_tags=False):

    criteria_writer_lookup = load_criteria_writer_lookup(filepath=os.path.join(folder, "criteria.jsonl"),
                                                         writer_suffixes=writer_suffixes)
    ratings_lookup = load_ratings_lookup(filepath=os.path.join(folder, "ratings.jsonl"),
                                         criteria_writer_lookup=criteria_writer_lookup,
                                         rater_suffixes=rater_suffixes)
    ratings_lookup = add_ratings_for_aggregated_writers(ratings_lookup=ratings_lookup,
                                                        writer_aliases_to_aggregate=writer_aliases_to_aggregate)
    preferences = load_human_preferences(filepath=os.path.join(
        folder, "illustration_pair_annotations.jsonl"), filter_imggen_models=filter_imggen_models)
    all_tags = set([tag for item in preferences
                    for tag in item.get("tags", [])])

    if os.path.exists(os.path.join(folder, "direct_preferences.jsonl")):
        preferences = merge_direct_llm_preferences(filepath=os.path.join(
            folder, "direct_preferences.jsonl"), preferences=preferences)
    preferences = merge_ratings_based_preferences(
        preferences=preferences, ratings_lookup=ratings_lookup)

    all_results = {res_type: res_vals for res_type,
                   res_vals in compute_agreement(preferences, consensus_items_only=consensus_items_only, rater_suffixes=rater_suffixes).items()}
    if apply_tags:
        for tag in all_tags:
            preferences_with_tag = [item for item in preferences
                                    if tag in item["tags"] and len(item["tags"]) == 1]
            results_with_tag = compute_agreement(
                preferences_with_tag,
                prefix=tag,
                consensus_items_only=consensus_items_only,
                rater_suffixes=rater_suffixes)
            all_results.update(results_with_tag)

    print("RESULTS BY WRITER:")
    print(json.dumps(all_results, indent=4))

    print("\nRESULTS BY RATER (ALL_items_where_humans_agree):")
    rater_results = compute_rater_performance_across_writers(
        all_results["ALL_items_where_humans_agree"])
    print(json.dumps(rater_results, indent=4))


if __name__ == "__main__":
    fire.Fire(main)
