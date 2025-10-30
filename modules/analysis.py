import os
import json
import numpy
import pandas
import itertools
import re
from sklearn.metrics import cohen_kappa_score, confusion_matrix


def compute_uncertainty_weighted_kappa(y1, y2, labels=None):
    confusion = confusion_matrix(y1, y2, labels=labels)
    n_classes = confusion.shape[0]
    sum0 = numpy.sum(confusion, axis=0)
    sum1 = numpy.sum(confusion, axis=1)
    expected = numpy.outer(sum0, sum1) / numpy.sum(sum0)

    w_mat = numpy.array([[0.0, 0.5, 0.5],
                         [0.5, 0.0, 1.0],
                         [0.5, 1.0, 0.0]])

    k = numpy.sum(w_mat * confusion) / numpy.sum(w_mat * expected)
    return 1 - k


def load_aligned_criteria(folder, aligned_columns, unique_columns):
    criteria_filepath = os.path.join(folder, "criteria.jsonl")
    with open(criteria_filepath) as f:
        items = [json.loads(item) for item in f]
    items = pandas.DataFrame(items)
    aligned_criteria = []
    for group_id, idxs in items.groupby(aligned_columns).groups.items():
        criteria_item = {k: v for k, v in items.loc[idxs[0]].to_dict().items()
                         if k in aligned_columns}
        for idx in idxs:
            item = items.loc[idx].to_dict()
            for k in unique_columns:
                criteria_item["{}_{}".format(
                    item["writer_alias"], k)] = item[k]
        aligned_criteria.append(criteria_item)
    return aligned_criteria


def load_ratings(folder,
                 llm_only=False,
                 select_writer_prefixes=None,
                 select_writer_suffixes=None,
                 select_rater_prefixes=None,
                 select_rater_suffixes=None,
                 include_criteria=False,
                 select_criteria_columns=[
                     "story", "fragment", "writer_alias", "criteria", "n_criteria"],
                 select_rating_columns=["illustration_id", "rater_alias", "score", "criteria_response"]):
    assert select_rater_suffixes is None or type(select_rater_suffixes) == list
    assert select_rater_prefixes is None or type(select_rater_prefixes) == list
    assert select_writer_suffixes is None or type(
        select_writer_suffixes) == list
    assert select_writer_prefixes is None or type(
        select_writer_prefixes) == list

    illustrations_filepath = os.path.join(folder, "illustrations.jsonl")
    illustrations_lookup = {}
    with open(illustrations_filepath) as f:
        for item in f:
            item = json.loads(item)
            illustrations_lookup[item["id"]] = item

    report = {"criteria": {}, "ratings": {}}

    ratings = []
    if not llm_only:
        human_ratings_filepath = os.path.join(folder, "human_ratings.jsonl")
        with open(human_ratings_filepath) as f:
            ratings = [json.loads(item) for item in f]
        report["ratings"]["human"] = {"n_ratings": len(ratings)}

    criteria_ids = set() if include_criteria else None
    llm_ratings_filepath = os.path.join(folder, "ratings.jsonl")
    with open(llm_ratings_filepath) as f:
        for item in f:
            item = json.loads(item)
            if select_rater_suffixes and not any([suffix in item["rater_alias"] for suffix in select_rater_suffixes]):
                continue
            if select_rater_prefixes and not any([prefix in item["rater_alias"] for prefix in select_rater_prefixes]):
                continue
            item = {k: v for k, v in item.items() if k in select_rating_columns or (
                include_criteria and k == "criteria_id")}
            ratings.append(item)
            if include_criteria:
                criteria_ids.add(item["criteria_id"])
            if item["rater_alias"] not in report["ratings"]:
                report["ratings"][item["rater_alias"]] = {
                    "n_ratings": 0, "n_ratings_by_condition": {}}
            report["ratings"][item["rater_alias"]]["n_ratings"] += 1
            condition = illustrations_lookup[item["illustration_id"]]["condition"]
            if condition not in report["ratings"][item["rater_alias"]]["n_ratings_by_condition"]:
                report["ratings"][item["rater_alias"]
                                  ]["n_ratings_by_condition"][condition] = 0
            report["ratings"][item["rater_alias"]
                              ]["n_ratings_by_condition"][condition] += 1

    report["ratings"]["ALL"] = sum(report["ratings"][rater]["n_ratings"]
                                   for rater in report["ratings"])

    if include_criteria:
        criteria = {}
        criteria_filepath = os.path.join(folder, "criteria.jsonl")
        with open(criteria_filepath) as f:
            for item in f:
                item = json.loads(item)
                criteria_id = item["id"]
                if criteria_id in criteria_ids:
                    item = {k: v for k, v in item.items()
                            if k in select_criteria_columns or k == "id"}
                    item = {"{}{}".format("criteria_" if (k in ratings[0] or k == "id") else "", k): v
                            for k, v in item.items()}
                    criteria[criteria_id] = item
                    if item["writer_alias"] not in report["criteria"]:
                        report["criteria"][item["writer_alias"]] = {
                            "n_criteria_sets": 0}
                    report["criteria"][item["writer_alias"]
                                       ]["n_criteria_sets"] += 1

        filtered_ratings = []
        for item in ratings:
            criteria_item = criteria[item["criteria_id"]]
            if select_writer_suffixes and not any([suffix in criteria_item["writer_alias"] for suffix in select_writer_suffixes]):
                continue
            if select_writer_prefixes and not any([prefix in criteria_item["writer_alias"] for prefix in select_writer_prefixes]):
                continue
            item.update(criteria_item)
            filtered_ratings.append(item)
        ratings = filtered_ratings

        report["criteria"]["ALL"] = sum(report["criteria"][writer]["n_criteria_sets"]
                                        for writer in report["criteria"])

    return ratings, report


def load_criteria_aligned_ratings(folder,
                                  select_writer_prefixes=None,
                                  select_writer_suffixes=None,
                                  select_rater_prefixes=None,
                                  select_rater_suffixes=None,
                                  select_criteria_columns=[
                                      "story", "fragment", "writer_alias", "criteria", "n_criteria"],
                                  select_rating_columns=[
                                      "rater_alias", "score", "criteria_response"],
                                  select_image_columns=["image"]):
    ratings, report = load_ratings(folder=folder,
                                   llm_only=True,
                                   select_rater_suffixes=select_rater_suffixes,
                                   select_rater_prefixes=select_rater_prefixes,
                                   select_writer_suffixes=select_writer_suffixes,
                                   select_writer_prefixes=select_writer_prefixes,
                                   include_criteria=True,
                                   select_criteria_columns=select_criteria_columns,
                                   select_rating_columns=select_rating_columns)
    ratings = pandas.DataFrame(ratings)
    criteria_writers = list(set(ratings["writer_alias"].values)) + ["ALL"]
    raters = list(set(ratings["rater_alias"].values)) + ["ALL"]
    criteria_aligned_ratings = []
    report = {"pre-alignment": report,
              "aligned_items": {"n_including_null": 0, "n_notnull": 0, "n_null": 0},
              "aligned_criteria": {writer: {"n_criteria_sets": 0, "criterion_counter": 0} for writer in criteria_writers},
              "aligned_ratings": {rater: {"n_ratings": 0,
                                          "score_counter": 0,
                                          "n_ratings_w_malformed_criteria_response": 0} for rater in raters}
              }

    for _, idxs in ratings.groupby(["illustration_id", "criteria_id"]).groups.items():
        rating_items = ratings.loc[idxs]
        constant_columns = ["illustration_id", "story",
                            "fragment", "criteria_id", "criteria", "n_criteria", "writer_alias", "image"]
        report["aligned_items"]["n_including_null"] += 1
        # If one rater didn't provide a score, skip all items associated with this illustration and criteria
        if None in set(rating_items["score"].values):
            report["aligned_items"]["n_null"] += 1
            continue
        rating_items = rating_items.to_dict(orient="records")
        aligned_item = {}
        for rating_item in rating_items:
            if not aligned_item:
                aligned_item.update({k: v for k, v in rating_item.items()
                                     if k in constant_columns})
                for alias in (aligned_item["writer_alias"], "ALL"):
                    report["aligned_criteria"][alias]["n_criteria_sets"] += 1
                    report["aligned_criteria"][alias]["criterion_counter"] += aligned_item["n_criteria"]

            rater = rating_item.pop("rater_alias")
            if not rating_item["criteria_response"]:
                criteria_response_is_malformed = True
            else:
                criteria_response_is_malformed = False
            # criteria_response = align_criteria_response(criteria=aligned_item["criteria"],
            #                                             criteria_response=rating_item["criteria_response"])
            # response_labels = [parse_criterion_response(criterion, criterion_response)
            #                    for criterion, criterion_response in zip(aligned_item["criteria"], criteria_response)]

            for column in select_rating_columns:
                if column in aligned_item or column not in rating_item:
                    continue
                aligned_item["{}_{}".format(
                    rater, column)] = rating_item[column]

            for alias in (rater, "ALL"):
                report["aligned_ratings"][alias]["n_ratings"] += 1
                report["aligned_ratings"][alias]["score_counter"] += rating_item["score"]
                report["aligned_ratings"][alias]["n_ratings_w_malformed_criteria_response"] += int(
                    criteria_response_is_malformed)

        criteria_aligned_ratings.append(aligned_item)

    report["aligned_items"]["n_notnull"] = len(criteria_aligned_ratings)

    for alias in report["aligned_criteria"]:
        report["aligned_criteria"][alias]["avg_n_criteria"] = (report["aligned_criteria"][alias]["criterion_counter"]
                                                               / report["aligned_criteria"][alias]["n_criteria_sets"])

    for alias in report["aligned_ratings"]:
        report["aligned_ratings"][alias]["avg_score"] = (report["aligned_ratings"][alias]["score_counter"]
                                                         / report["aligned_ratings"][alias]["n_ratings"])
        report["aligned_ratings"][alias]["percent_malformed_criteria_response"] = (report["aligned_ratings"][alias]["n_ratings_w_malformed_criteria_response"]
                                                                                   / report["aligned_ratings"][alias]["n_ratings"])

    return criteria_aligned_ratings, report


def load_illustrations(folder,
                       select_data_tags=None):
    illustrations = pandas.read_json(os.path.join(
        folder, "illustrations.jsonl"), lines=True)
    if select_data_tags:
        if type(select_data_tags) == str:
            select_data_tags = [select_data_tags]
        illustrations = illustrations[illustrations["data_tags"].apply(
            lambda tags: bool(set(tags).intersection(set(select_data_tags))))]

    imggen = pandas.read_json(os.path.join(folder, "imggen.jsonl"), lines=True)
    illustrations = illustrations.merge(imggen.set_index("id")["model"],
                                        left_on="imggen_id",
                                        right_index=True)
    illustrations = illustrations.to_dict(orient="records")

    ratings = pandas.read_json(os.path.join(
        folder, "ratings.jsonl"), lines=True).astype({"rating": "Int64"})
    ratings_groups = ratings.groupby("illustration_id").groups

    for illustration in illustrations:
        ratings_idxs = ratings_groups[illustration["id"]]
        illustr_ratings = ratings.loc[ratings_idxs].to_dict(orient="records")
        illustration["ratings"] = {rating_item["rater_alias"]: rating_item["rating"]
                                   for rating_item in illustr_ratings}
        illustration["file"] = os.path.join(
            folder, "images", illustration["file"])

    illustrations = pandas.DataFrame(illustrations)
    return illustrations


def get_fragment_aligned_illustrations(illustrations, category_keys):
    aligned_illustrations = []
    fragment_groups = illustrations.groupby("fragment").groups.values()
    for idxs in fragment_groups:
        illustr_group = illustrations.loc[idxs].to_dict(orient="records")
        aligned_illustrs = {"story": illustr_group[0]["story"],
                            "position": illustr_group[0]["position"],
                            "fragment": illustr_group[0]["fragment"],
                            "caption": illustr_group[0]["caption"]}
        for illustr_item in illustr_group:
            category = "_".join(["{}".format(illustr_item[key])
                                 for key in category_keys])
            aligned_illustrs["{}_file".format(category)] = illustr_item["file"]
            aligned_illustrs["{}_ratings".format(
                category)] = illustr_item["ratings"]
        aligned_illustrations.append(pandas.DataFrame([aligned_illustrs]))
    return aligned_illustrations


def ratings_report_for_aligned_illustrations(aligned_illustrations):
    ratings_by_alias = {}
    for aligned_illustrs in aligned_illustrations:
        ratings_cols = [
            col for col in aligned_illustrs.columns if col.endswith("ratings")]
        aligned_illustrs = aligned_illustrs.to_dict(orient="records")[0]
        model_ratings = {}
        for rating_col in ratings_cols:
            model = "_".join(rating_col.split("_")[:-1])
            for alias, rating in aligned_illustrs[rating_col].items():
                if alias not in ratings_by_alias:
                    ratings_by_alias[alias] = []
                model_ratings[model] = rating
        ratings_by_alias[alias].append(model_ratings)

    report = {}
    for alias, rating_items in ratings_by_alias.items():
        report[alias] = {}
        for item in rating_items:
            for model, rating in item.items():
                if model not in report[alias]:
                    report[alias][model] = []
                report[alias][model].append(rating)
        report[alias] = {"mean_ratings": {model: numpy.mean(ratings).item()
                                          for model, ratings in report[alias].items()}}
    return report


def create_illustration_index(folder, index_keys):
    with open(os.path.join(folder, "illustrations.jsonl")) as f:
        illustrations = [json.loads(item) for item in f]
    index = set()
    for illustration in illustrations:
        values = tuple([illustration[key] for key in index_keys])
        index.add(values)
    return index


def compute_interrater_agreement(ratings):

    single_ratings = pandas.DataFrame(ratings)
    grouped_ratings = []

    for illustration_id, idxs in single_ratings.groupby("illustration_id").groups.items():
        if len(idxs) > 1:
            grouped_item = {"illustration_id": illustration_id}
            grouped_item.update({item["rater_alias"]: item["rating"]
                                 for item in single_ratings.loc[idxs].to_dict(orient="records")})
            grouped_ratings.append(grouped_item)

    grouped_ratings = pandas.DataFrame(grouped_ratings)
    grouped_ratings = grouped_ratings.set_index("illustration_id")

    agreement = {}
    for rater_a, rater_b in itertools.combinations(grouped_ratings.columns, 2):
        rater_a_provided = grouped_ratings[rater_a].notnull()
        rater_b_provided = grouped_ratings[rater_b].notnull()
        selected_ratings = grouped_ratings[rater_a_provided & rater_b_provided]
        if len(selected_ratings):
            agreement_score = cohen_kappa_score(
                selected_ratings[rater_a].astype(int).values,
                selected_ratings[rater_b].astype(int).values,
                weights="linear").item()
            agreement["{},{}".format(rater_a, rater_b)] = {"n_items": len(selected_ratings),
                                                           "weighted_kappa": agreement_score}

    return agreement


def extract_criterion_num(criterion):
    return criterion.split(".")[0]


def parse_criterion_response(criterion, criterion_with_response):
    if not criterion_with_response:
        response_label = False
    elif '✓' in criterion_with_response:
        response_label = True
    else:
        response_label = False
    return response_label


def align_criteria_response(criteria, criteria_response):
    criteria_nums = [extract_criterion_num(criterion)
                     for criterion in criteria]
    criteria_num_to_response = {num: None for num in criteria_nums}
    for response in criteria_response:
        response_num = extract_criterion_num(response)
        if response_num not in criteria_num_to_response:  # hallucinated criterion number
            continue
        if criteria_num_to_response[response_num] is None:
            criteria_num_to_response[response_num] = response
        # Favor responses that have satisfaction indicators ("✓", "✗", "X", "☓")
        else:
            if any(['✓' in response, '✗' in response, 'X' in response, '☓' in response]):
                criteria_num_to_response[response_num] = response
    aligned_criteria_response = list(criteria_num_to_response.values())
    return aligned_criteria_response


def extract_criterion_level_responses(aligned_ratings):
    responses = {}
    for aligned_item in aligned_ratings:
        illustration_id = aligned_item["illustration_id"]
        criteria_id = aligned_item["criteria_id"]
        criteria_writer = aligned_item["writer_alias"]
        criterion_nums = [extract_criterion_num(criterion) for criterion
                          in aligned_item["criteria"]]
        for alias, alias_ratings in aligned_item["ratings"].items():
            for criterion_num, response_label in zip(criterion_nums,
                                                     alias_ratings["criterion_response_labels"]):
                response_id = (illustration_id, criteria_id,
                               criterion_num, criteria_writer)
                if response_id not in responses:
                    responses[response_id] = {}
                responses[response_id]["rater_{}".format(
                    alias)] = response_label

    responses = [{"illustration_id": response_id[0], "criteria_id": response_id[1], "criterion_num": response_id[2], "criteria_writer": response_id[3], **ratings}
                 for response_id, ratings in responses.items()]
    return responses


def compute_criterion_level_response_agreement(responses):
    responses_df = pandas.DataFrame(responses)
    raters = [col for col in responses_df.columns
              if col.startswith("rater")]
    writers = list(set(responses_df["criteria_writer"].values)) + ["ALL"]
    agreement = {}
    for writer in writers:
        if writer == "ALL":
            selected_responses = responses_df[:]
        else:
            selected_responses = responses_df[responses_df["criteria_writer"] == writer]
        agreement["criteria_writer_{}".format(writer)] = {}
        for rater_a, rater_b in itertools.combinations(raters, 2):
            rater_a_provided = selected_responses[rater_a].notnull()
            rater_b_provided = selected_responses[rater_b].notnull()
            selected_ratings = selected_responses[rater_a_provided &
                                                  rater_b_provided]
            if len(selected_ratings):
                agreement_score = cohen_kappa_score(
                    selected_ratings[rater_a].astype(int).values,
                    selected_ratings[rater_b].astype(int).values,
                    weights=None).item()
                agreement["criteria_writer_{}".format(writer)]["{},{}".format(rater_a, rater_b)] = {"n_criterion_level_items": len(selected_ratings),
                                                                                                    "kappa": agreement_score}
    return agreement


def compute_evallm_agreement_metric(human_labels, llm_labels):
    '''Agreement metric from the paper "EvalLM: Interactive Evaluation of Large Language Model Prompts on User-Defined Criteria
    (https://arxiv.org/abs/2309.13633)
    Metric description in Section 6.1.3: "Following LLM-as-a-
    judge, we calculate the agreement between human and automated
    evaluations based on two cases: (1) if the majority of human eval-
    uators agreed on a vote, then we count an agreement if the LLM
    evaluation agrees with this majority vote, or (2) if there was no
    majority vote between human evaluators, then we calculate the
    proportion of annotators that the LLM evaluation agreed with."
    '''
    assert len(human_labels) == len(llm_labels)
    n_labels = max([lbl for lbls in human_labels for lbl in lbls]) + 1
    agreement_values = []
    for hum_lbls, llm_lbl in zip(human_labels, llm_labels):
        hum_lbls = numpy.array(hum_lbls)
        votes_per_label = numpy.bincount(hum_lbls, minlength=n_labels)
        max_num_votes = numpy.max(votes_per_label).item()
        if max_num_votes / len(hum_lbls) > 0.5:  # there was a majority vote
            majority_human_label = numpy.argmax(votes_per_label)
            llm_agrees_with_human = float(llm_lbl == majority_human_label)
        else:  # no majority vote
            llm_agrees_with_human = (numpy.sum(
                llm_lbl == hum_lbls) / len(hum_lbls)).item()
        agreement_values.append(llm_agrees_with_human)
    agreement_score = numpy.mean(agreement_values).item()
    return agreement_score
