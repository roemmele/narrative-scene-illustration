import json
import fire
import os
import uuid
from tqdm import tqdm
from itertools import combinations
import numpy
from sklearn.metrics import cohen_kappa_score


def load_gold_criteria_responses(filepath, label_map={"✓": 1, "?": 0, "✗": -1}):
    with open(filepath, "r") as f:
        gold_criteria_responses = json.load(f)
        gold_criteria_responses = {
            (item["illustration_id"], item["criteria_id"]): [label_map[extract_response_label(response)] for response in item["responses"]]
            for item in gold_criteria_responses}
    return gold_criteria_responses


def compute_response_agreement_with_gold(criteria_responses_lookup,
                                         gold_criteria_responses,
                                         label_map={"✓": 1, "?": 0, "✗": -1}):

    labels_by_rater = {}
    for writer_alias in criteria_responses_lookup:
        for criteria_id in criteria_responses_lookup[writer_alias]:
            for rater_alias in criteria_responses_lookup[writer_alias][criteria_id]:
                if rater_alias not in labels_by_rater:
                    labels_by_rater[rater_alias] = {}
                for illustr_id in criteria_responses_lookup[writer_alias][criteria_id][rater_alias]:
                    if (illustr_id, criteria_id) in gold_criteria_responses:
                        labels = [extract_response_label(criterion_response) for criterion_response
                                  in criteria_responses_lookup[writer_alias][criteria_id][rater_alias][illustr_id]]
                        labels = [label_map[label] for label in labels]
                        labels_by_rater[rater_alias][(
                            illustr_id, criteria_id)] = labels

    agreement_scores = {}
    flat_gold_labels = []
    for illust_criteria_id in gold_criteria_responses:
        flat_gold_labels.extend(gold_criteria_responses[illust_criteria_id])
    flat_gold_labels = numpy.array(flat_gold_labels)
    for rater_alias in labels_by_rater:
        flat_rater_labels = []
        for illust_criteria_id in gold_criteria_responses:
            flat_rater_labels.extend(
                labels_by_rater[rater_alias][illust_criteria_id])
        flat_rater_labels = numpy.array(flat_rater_labels)
        assert len(flat_gold_labels) == len(flat_rater_labels)
        kappa_score = cohen_kappa_score(
            flat_gold_labels, flat_rater_labels, weights="linear").item()
        agreement_scores[rater_alias] = {
            "n_criterion_responses": len(flat_gold_labels),
            "linear_weighted_kappa_score": kappa_score}
    return agreement_scores


def get_aggregated_writer_alias_list(writer_aliases_to_aggregate):
    aggregated_aliases = []
    for alias_subset_size in range(2, len(writer_aliases_to_aggregate) + 1):
        for alias_subset in combinations(writer_aliases_to_aggregate, alias_subset_size):
            aggregated_alias = [alias for alias in alias_subset]
            aggregated_aliases.append(aggregated_alias)
    return aggregated_aliases


def load_criteria_lookup(filepath, writer_suffixes=None, aggregated_writer_alias_list=None):
    criteria_lookup = {}
    criteria_ids_aligned_by_fragment_id = {}
    with open(filepath, "r") as f:
        for line in f:
            item = json.loads(line)
            if writer_suffixes and not any(item["writer_alias"].endswith(suffix) for suffix in writer_suffixes):
                continue
            criteria_lookup[item["id"]] = {
                "writer_alias": item["writer_alias"], "criteria": item["criteria"]}
            if item["fragment_id"] not in criteria_ids_aligned_by_fragment_id:
                criteria_ids_aligned_by_fragment_id[item["fragment_id"]] = {}
            criteria_ids_aligned_by_fragment_id[item["fragment_id"]
                                                ][item["writer_alias"]] = item["id"]

    aggregated_criteria_lookup = {}
    for alias_subset in aggregated_writer_alias_list:
        for fragment_id in criteria_ids_aligned_by_fragment_id:
            aggregated_criteria_id = str(uuid.uuid4())
            aggregated_criteria_lookup[aggregated_criteria_id] = {
                "writer_alias": "AGGREGATED:{}".format("_".join(alias_subset)),
                "criteria_ids": [criteria_ids_aligned_by_fragment_id[fragment_id][alias]
                                 for alias in alias_subset],
                "criteria": []}
            for alias in criteria_ids_aligned_by_fragment_id[fragment_id]:
                if alias in alias_subset:
                    aggregated_criteria_lookup[aggregated_criteria_id]["criteria"] += criteria_lookup[
                        criteria_ids_aligned_by_fragment_id[fragment_id][alias]]["criteria"]
    return criteria_lookup, aggregated_criteria_lookup


def fix_mismatched_criteria_response(criteria, criteria_response):
    if not len(criteria) > len(criteria_response):
        # print("Warning: criteria response is longer than criteria, will truncate to be same length as criteria")
        criteria_response = criteria_response[:len(criteria)]
    else:
        assert len(criteria) > len(criteria_response)
        # print("Warning: criteria response is shorter than criteria, will expand to be same length as criteria")
        n_missing_responses = len(criteria) - len(criteria_response)
        for i in range(-n_missing_responses, 0):
            criteria_response.append(criteria[i])
    assert len(criteria) == len(criteria_response)
    return criteria_response


def load_criteria_responses_lookup(filepath,
                                   criteria_lookup,
                                   rater_suffixes=None):
    criteria_responses_lookup = {}
    with open(filepath, "r") as f:
        for line in f:
            item = json.loads(line)
            if rater_suffixes and not any(item["rater_alias"].endswith(suffix) for suffix in rater_suffixes):
                continue
            illustr_id = item["illustration_id"]
            if not item["criteria_id"] or item["criteria_id"] not in criteria_lookup:
                continue
            writer_alias = criteria_lookup[item["criteria_id"]]["writer_alias"]
            if writer_alias not in criteria_responses_lookup:
                criteria_responses_lookup[writer_alias] = {}
            rater_alias = "{}{}{}".format(
                item["rater_alias"], "_" if item["data_tags"] else "", "_".join(item["data_tags"]))
            criteria_id = item["criteria_id"]
            if criteria_id not in criteria_responses_lookup[writer_alias]:
                criteria_responses_lookup[writer_alias][criteria_id] = {}
            assert item["criteria"] == criteria_lookup[criteria_id]["criteria"]
            if len(item["criteria"]) != len(item["criteria_response"]):
                item["criteria_response"] = fix_mismatched_criteria_response(
                    criteria=item["criteria"], criteria_response=item["criteria_response"])
            if rater_alias not in criteria_responses_lookup[writer_alias][criteria_id]:
                criteria_responses_lookup[writer_alias][criteria_id][rater_alias] = {
                }
            criteria_responses_lookup[writer_alias][criteria_id][rater_alias][illustr_id] = item["criteria_response"]

    return criteria_responses_lookup


def compute_response_agreement_between_raters(criteria_responses_lookup,
                                              label_map={"✓": 1, "?": 0, "✗": -1}):
    labels_by_rater = {}
    for writer_alias in criteria_responses_lookup:
        for criteria_id in criteria_responses_lookup[writer_alias]:
            for rater_alias in criteria_responses_lookup[writer_alias][criteria_id]:
                if rater_alias not in labels_by_rater:
                    labels_by_rater[rater_alias] = []
                for illustr_id in criteria_responses_lookup[writer_alias][criteria_id][rater_alias]:
                    labels = [extract_response_label(criterion_response) for criterion_response in
                              criteria_responses_lookup[writer_alias][criteria_id][rater_alias][illustr_id]]
                    labels = [label_map[label] for label in labels]
                    labels_by_rater[rater_alias].extend(labels)
    agreement_scores = {}
    for (rater1, rater2) in combinations(labels_by_rater.keys(), 2):
        labels1 = numpy.array(labels_by_rater[rater1])
        labels2 = numpy.array(labels_by_rater[rater2])
        assert len(labels1) == len(labels2)
        kappa_score = cohen_kappa_score(
            labels1, labels2, weights="linear").item()
        agreement_scores["{}_{}".format(rater1, rater2)] = {
            "n_criterion_responses": len(labels1),
            "linear_weighted_kappa_score": kappa_score}
    return agreement_scores


def add_criteria_responses_for_aggregated_writers(criteria_responses_lookup,
                                                  criteria_lookup,
                                                  aggregated_criteria_lookup):
    # import pdb
    # pdb.set_trace()
    aggregated_criteria_responses_lookup = {}
    for aggregated_criteria_id in tqdm(aggregated_criteria_lookup, desc="iterating over aggregated criteria"):
        aggregated_alias = aggregated_criteria_lookup[aggregated_criteria_id]["writer_alias"]
        aggregated_criteria_ids = aggregated_criteria_lookup[aggregated_criteria_id]["criteria_ids"]
        if aggregated_alias not in aggregated_criteria_responses_lookup:
            aggregated_criteria_responses_lookup[aggregated_alias] = {}
        if aggregated_criteria_id not in aggregated_criteria_responses_lookup[aggregated_alias]:
            aggregated_criteria_responses_lookup[aggregated_alias][aggregated_criteria_id] = {
            }
        for criteria_id in aggregated_criteria_ids:
            writer_alias = criteria_lookup[criteria_id]["writer_alias"]
            if criteria_id not in criteria_responses_lookup[writer_alias]:
                continue
            for rater_alias in criteria_responses_lookup[writer_alias][criteria_id]:
                if rater_alias not in aggregated_criteria_responses_lookup[aggregated_alias][aggregated_criteria_id]:
                    aggregated_criteria_responses_lookup[aggregated_alias][aggregated_criteria_id][rater_alias] = {
                    }
                for illustr_id in criteria_responses_lookup[writer_alias][criteria_id][rater_alias]:
                    if illustr_id not in aggregated_criteria_responses_lookup[aggregated_alias][aggregated_criteria_id][rater_alias]:
                        aggregated_criteria_responses_lookup[aggregated_alias][aggregated_criteria_id][rater_alias][illustr_id] = [
                        ]
                    aggregated_criteria_responses_lookup[aggregated_alias][aggregated_criteria_id][rater_alias][
                        illustr_id] += criteria_responses_lookup[writer_alias][criteria_id][rater_alias][illustr_id]
    return aggregated_criteria_responses_lookup


def extract_response_label(response):
    if '✓' in response or '✔' in response:
        return '✓'
    elif '?' in response:
        return '?'
    else:
        return '✗'


def determine_active_criteria(criteria, all_criteria_responses):
    if not len(set([len(responses) for responses in all_criteria_responses])) == 1:
        print("Warning: criteria responses are not all the same length")
        import pdb
        pdb.set_trace()
    active_criteria = set()
    for criterion, criterion_responses in zip(criteria, zip(*all_criteria_responses)):
        response_labels = [extract_response_label(
            response) for response in criterion_responses]
        if len(set(response_labels)) > 1:
            active_criteria.add(criterion)
    return active_criteria


def determine_distinct_criteria(criteria, all_criteria_responses):
    distinct_criteria = {}
    for criterion, criterion_responses in zip(criteria, zip(*all_criteria_responses)):
        response_labels = tuple([extract_response_label(
            response) for response in criterion_responses])
        if response_labels not in distinct_criteria:
            distinct_criteria[response_labels] = criterion
    distinct_criteria = list(distinct_criteria.values())
    return distinct_criteria


def get_criteria_statistics(criteria_lookup):
    criteria_stats = {}
    for criteria_id in criteria_lookup:
        criteria_item = criteria_lookup[criteria_id]
        writer_alias = criteria_item["writer_alias"]
        if writer_alias not in criteria_stats:
            criteria_stats[writer_alias] = {
                "n_criteria_sets": 0, "n_total_criterions": 0}
        criteria_stats[writer_alias]["n_criteria_sets"] += 1
        criteria_stats[writer_alias]["n_total_criterions"] += len(
            criteria_item["criteria"])

    for writer_alias in criteria_stats:
        criteria_stats[writer_alias]["mean_n_criteria_per_set"] = criteria_stats[writer_alias][
            "n_total_criterions"] / criteria_stats[writer_alias]["n_criteria_sets"]
    return criteria_stats


def get_criteria_response_report(criteria_responses_lookup, criteria_lookup):
    criterion_is_active = {}
    criterion_is_distinct = {}
    for writer_alias in criteria_responses_lookup:
        if writer_alias not in criterion_is_active:
            criterion_is_active[writer_alias] = {}
        if writer_alias not in criterion_is_distinct:
            criterion_is_distinct[writer_alias] = {}
        for criteria_id in criteria_responses_lookup[writer_alias]:
            for rater_alias in criteria_responses_lookup[writer_alias][criteria_id]:
                if rater_alias not in criterion_is_active[writer_alias]:
                    criterion_is_active[writer_alias][rater_alias] = {}
                if rater_alias not in criterion_is_distinct[writer_alias]:
                    criterion_is_distinct[writer_alias][rater_alias] = {}
                criteria_responses = [criteria_responses_lookup[writer_alias][criteria_id][rater_alias][illustr_id]
                                      for illustr_id in criteria_responses_lookup[writer_alias][criteria_id][rater_alias]]
                if len(criteria_responses) > 0:
                    for criterion in criteria_lookup[criteria_id]["criteria"]:
                        if criterion not in criterion_is_active[writer_alias][rater_alias]:
                            criterion_is_active[writer_alias][rater_alias][criterion] = False
                    active_criteria = determine_active_criteria(
                        criteria=criteria_lookup[criteria_id]["criteria"],
                        all_criteria_responses=criteria_responses)
                    for criterion in active_criteria:
                        criterion_is_active[writer_alias][rater_alias][criterion] = True

                    for criterion in criteria_lookup[criteria_id]["criteria"]:
                        if criterion not in criterion_is_distinct[writer_alias][rater_alias]:
                            criterion_is_distinct[writer_alias][rater_alias][criterion] = False
                    distinct_criteria = determine_distinct_criteria(
                        criteria=criteria_lookup[criteria_id]["criteria"],
                        all_criteria_responses=criteria_responses)
                    for criterion in distinct_criteria:
                        criterion_is_distinct[writer_alias][rater_alias][criterion] = True

    # import pdb
    # pdb.set_trace()
    criteria_response_report = {}
    for writer_alias in criterion_is_active:
        criteria_response_report[writer_alias] = {}
        for rater_alias in criterion_is_active[writer_alias]:
            n_active_criteria = sum(
                criterion_is_active[writer_alias][rater_alias].values())
            n_total_criteria_in_active_analysis = len(
                criterion_is_active[writer_alias][rater_alias])

            n_distinct_criteria = sum(
                criterion_is_distinct[writer_alias][rater_alias].values())
            n_total_criteria_in_distinct_analysis = len(
                criterion_is_distinct[writer_alias][rater_alias])

            criteria_response_report[writer_alias][rater_alias] = {
                "n_active_criteria": n_active_criteria,
                "n_total_criteria_in_active_analysis": n_total_criteria_in_active_analysis,
                "percent_active_criteria": n_active_criteria / n_total_criteria_in_active_analysis,
                "n_distinct_criteria": n_distinct_criteria,
                "n_total_criteria_in_distinct_analysis": n_total_criteria_in_distinct_analysis,
                "percent_distinct_criteria": n_distinct_criteria / n_total_criteria_in_distinct_analysis}
    return criteria_response_report


def main(folder,
         writer_suffixes=[
             "criteria-generation-for-fragment-illustration-evaluation-1-exemplar-no-history-dynamic-length-necessity-atomicity-flexibility-improved-exemplar-with-atomicity-emphasis-updated"],
         rater_suffixes=[
             "fragment-illustration-evaluation-criteria-based-1-exemplars-no-image-responses-only-include-maybe-updated-exemplar"],
         writer_aliases_to_aggregate=["gpt-4o-2024-05-13_criteria-generation-for-fragment-illustration-evaluation-1-exemplar-no-history-dynamic-length-necessity-atomicity-flexibility-improved-exemplar-with-atomicity-emphasis-updated",
                                      "meta/meta-llama-3.1-405b-instruct_criteria-generation-for-fragment-illustration-evaluation-1-exemplar-no-history-dynamic-length-necessity-atomicity-flexibility-improved-exemplar-with-atomicity-emphasis-updated",
                                      "claude-3-5-sonnet-20240620_criteria-generation-for-fragment-illustration-evaluation-1-exemplar-no-history-dynamic-length-necessity-atomicity-flexibility-improved-exemplar-with-atomicity-emphasis-updated"],
         gold_responses_filename="sampled_criteria_responses_for_eval.json"):
    aggregated_writer_alias_list = get_aggregated_writer_alias_list(
        writer_aliases_to_aggregate)
    criteria_lookup, aggregated_criteria_lookup = load_criteria_lookup(filepath=os.path.join(folder, "criteria.jsonl"),
                                                                       writer_suffixes=writer_suffixes,
                                                                       aggregated_writer_alias_list=aggregated_writer_alias_list)
    criteria_responses_lookup = load_criteria_responses_lookup(
        filepath=os.path.join(folder, "ratings.jsonl"),
        criteria_lookup=criteria_lookup,
        rater_suffixes=rater_suffixes)
    aggregated_criteria_responses_lookup = add_criteria_responses_for_aggregated_writers(
        criteria_responses_lookup=criteria_responses_lookup,
        criteria_lookup=criteria_lookup,
        aggregated_criteria_lookup=aggregated_criteria_lookup)

    criteria_response_agreement_between_raters = compute_response_agreement_between_raters(
        criteria_responses_lookup=criteria_responses_lookup)
    print("CRITERIA RESPONSE AGREEMENT BETWEEN RATERS:")
    print(json.dumps(criteria_response_agreement_between_raters, indent=4))

    if os.path.exists(os.path.join(folder, gold_responses_filename)):
        gold_criteria_responses = load_gold_criteria_responses(
            filepath=os.path.join(folder, gold_responses_filename))
        criteria_response_agreement_with_gold = compute_response_agreement_with_gold(
            criteria_responses_lookup=criteria_responses_lookup,
            gold_criteria_responses=gold_criteria_responses)
        print("CRITERIA RESPONSE AGREEMENT WITH GOLD:")
        print(json.dumps(criteria_response_agreement_with_gold, indent=4))

    criteria_lookup.update(aggregated_criteria_lookup)
    criteria_responses_lookup.update(aggregated_criteria_responses_lookup)

    criteria_report = get_criteria_statistics(criteria_lookup)
    print("CRITERIA STATISTICS:")
    # import pdb
    # pdb.set_trace()
    print(json.dumps(criteria_report, indent=4))

    # print("\n\nCRITERIA RESPONSE STATISTICS:")
    # criteria_response_report = get_criteria_response_report(criteria_responses_lookup=criteria_responses_lookup,
    #                                                         criteria_lookup=criteria_lookup)
    # print(json.dumps(criteria_response_report, indent=4))


if __name__ == "__main__":
    fire.Fire(main)
