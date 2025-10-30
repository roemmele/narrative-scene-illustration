import re


def postprocess_fn_for_fragment_illustration_evaluation_criteria_based_analysis_first(text):
    criteria_response = re.search(
        '.*(?=\n[\\W]*Number)', text, flags=re.DOTALL)
    if criteria_response:
        criteria_response = criteria_response.group()
    else:
        criteria_response = text
    criteria_response = [response.strip()
                         for response in re.findall('([0-9]+\\..+)', criteria_response)]

    response_labels = []
    for response in criteria_response:
        if '✓' in response:
            response_label = True
        else:
            response_label = False
        response_labels.append(response_label)
    score = len([label for label in response_labels if label == True])

    return {"criteria_response": criteria_response, "score": score}


def postprocess_fn_for_fragment_illustration_evaluation_criteria_based_analysis_first_include_maybe(text):
    criteria_response = re.search(
        '.*(?=\n[\\W]*Number)', text, flags=re.DOTALL)
    if criteria_response:
        criteria_response = criteria_response.group()
    else:
        criteria_response = text
    criteria_response = [response.strip()
                         for response in re.findall('([0-9]+\\..+)', criteria_response)]

    response_labels = []
    for response in criteria_response:
        if '✓' in response:
            response_label = 1.0
        elif '🤔' in response:
            response_label = 0.5
        else:
            response_label = 0.0
        response_labels.append(response_label)
    score = sum(response_labels)

    return {"criteria_response": criteria_response, "score": score}


def postprocess_fn_for_fragment_illustration_evaluation_criteria_based_analysis_first_emoji_scale(text):
    criteria_response = re.search(
        '.*(?=\n[\\W]*Number)', text, flags=re.DOTALL)
    if criteria_response:
        criteria_response = criteria_response.group()
    else:
        criteria_response = text
    criteria_response = [response.strip()
                         for response in re.findall('([0-9]+\\..+)', criteria_response)]

    response_labels = []
    for response in criteria_response:
        if '🙂' in response:
            response_label = 1.0
        elif '😐' in response:
            response_label = 0.5
        else:
            response_label = 0.0
        response_labels.append(response_label)
    score = sum(response_labels)

    return {"criteria_response": criteria_response, "score": score}


def postprocess_fn_for_fragment_illustration_evaluation_criteria_based_analysis_first_traffic_light_color_emoji_scale(text):
    criteria_response = re.search(
        '.*(?=\n[\\W]*Number)', text, flags=re.DOTALL)
    if criteria_response:
        criteria_response = criteria_response.group()
    else:
        criteria_response = text
    criteria_response = [response.strip()
                         for response in re.findall('([0-9]+\\..+)', criteria_response)]

    response_labels = []
    for response in criteria_response:
        if '🟢' in response:
            response_label = 1.0
        elif '🟡' in response:
            response_label = 0.5
        else:
            response_label = 0.0
        response_labels.append(response_label)
    score = sum(response_labels)

    return {"criteria_response": criteria_response, "score": score}


def postprocess_fn_for_fragment_illustration_evaluation_criteria_based_point_scheme(text):
    criteria_response = re.search(
        '.*(?=\n[\\W]*Total Number)', text, flags=re.DOTALL)
    if criteria_response:
        criteria_response = criteria_response.group()
    else:
        criteria_response = text
    criteria_response = [response.strip()
                         for response in re.findall('([0-9]+\\..+)', criteria_response)]

    response_scores = []
    for response in criteria_response:
        response_score_obj = re.search(r"\[([0-9]+) out of [0-9]+", response)
        try:
            response_score = int(response_score_obj.group(1))
        except Exception as e:
            print("Warning: failed to parse response score from '{}'".format(response))
            if isinstance(e, KeyboardInterrupt):
                raise
            response_score = 0
        response_scores.append(response_score)
    score = sum(response_scores)
    return {"criteria_response": criteria_response, "score": score}


def postprocess_fn_for_fragment_illustration_evaluation_criteria_based_analysis_first_numerical_scale(text):
    criteria_response = re.search(
        '.*(?=\n[\\W]*Number)', text, flags=re.DOTALL)
    if criteria_response:
        criteria_response = criteria_response.group()
    else:
        criteria_response = text
    criteria_response = [response.strip()
                         for response in re.findall('([0-9]+\\..+)', criteria_response)]

    response_labels = []
    for response in criteria_response:
        response = response.strip()
        try:
            response_label = float(response[-1])
        except ValueError:
            response_label = 0.0
        response_labels.append(response_label)
    score = sum(response_labels)

    return {"criteria_response": criteria_response, "score": score}


def postprocess_fn_for_fragment_illustration_evaluation_criteria_based_responses_only(text):
    criteria_response = re.findall(
        r'(?:\d+)\.\s+(?:.*?)\s*(?:\n\s*)?(?:[✓✔✗✘X])', text, flags=re.DOTALL)
    criteria_response = [response.replace("\n", " ")
                         for response in criteria_response]
    response_labels = []
    for response in criteria_response:
        if '✓' in response or '✔' in response:
            response_label = True
        else:
            response_label = False
        response_labels.append(response_label)
    score = len([label for label in response_labels if label == True])
    return {"criteria_response": criteria_response, "score": score}


def postprocess_fn_for_fragment_illustration_evaluation_criteria_based_responses_only_include_maybe(text):
    criteria_response = re.findall(
        r'(?:\d+)\.\s+(?:.*?)\s*(?:\n\s*)?(?:[✓✔✗✘X\?])', text, flags=re.DOTALL)
    criteria_response = [response.replace("\n", " ")
                         for response in criteria_response]
    response_labels = []
    for response in criteria_response:
        if '✓' in response or '✔' in response:
            response_label = 1.0
        elif '🤔' in response:
            response_label = 0.5
        else:
            response_label = 0.0
        response_labels.append(response_label)
    score = sum(response_labels)
    return {"criteria_response": criteria_response, "score": score}


def postprocess_fn_for_fragment_illustration_evaluation_criteria_based_responses_only_include_maybe_question_mark(text):
    criteria_response = re.findall(
        r'(?:\d+)\.\s+(?:.*?)\s*(?:\n\s*)?(?:[✓✔✗✘X\?])', text, flags=re.DOTALL)
    criteria_response = [response.replace("\n", " ")
                         for response in criteria_response]
    response_labels = []
    for response in criteria_response:
        if '✓' in response or '✔' in response:
            response_label = 1.0
        elif '?' in response:
            response_label = 0.5
        else:
            response_label = 0.0
        response_labels.append(response_label)
    score = sum(response_labels)
    return {"criteria_response": criteria_response, "score": score}


def postprocess_fn_for_fragment_illustration_evaluation_criteria_based_responses_only_include_maybe_question_mark_negative_counterparts(text):
    criteria_response = re.findall(
        r'(?:!?\d+)\.\s+(?:.*?)\s*(?:\n\s*)?(?:[✓✔✗✘X\?])', text, flags=re.DOTALL)
    criteria_response = [response.replace("\n", " ")
                         for response in criteria_response]
    response_labels = []
    for response in criteria_response:
        if '✓' in response or '✔' in response:
            if response.startswith("!"):
                response_label = -1.0
            else:
                response_label = 1.0
        elif '?' in response:
            if response.startswith("!"):
                response_label = -0.5
            else:
                response_label = 0.5
        else:
            response_label = 0.0
        response_labels.append(response_label)
    score = sum(response_labels)
    return {"criteria_response": criteria_response, "score": score}


def postprocess_fn_for_fragment_illustration_evaluation_criteria_based_responses_only_yes_no(text):
    criteria_response = re.findall(
        r'(?:\d+)\.\s+(?:.*?)\s*(?:\n\s*)?(?:Yes|No)', text, flags=re.DOTALL)
    criteria_response = [response.replace("\n", " ")
                         for response in criteria_response]
    response_labels = []
    for response in criteria_response:
        if 'Yes' in response:
            response_label = True
        else:
            response_label = False
        response_labels.append(response_label)
    score = len([label for label in response_labels if label == True])
    return {"criteria_response": criteria_response, "score": score}


def postprocess_fn_for_fragment_illustration_evaluation_no_criteria_baseline(text):
    score = re.search('([0-9]+)', text)
    if score:
        score = int(score.group())
        explanation = re.search('(?<={}).*'.format(score),
                                text, flags=re.DOTALL).group().strip()
    else:
        score = 0
        explanation = text
    return {"explanation": explanation, "score": score}


def postprocess_fn_for_fragment_illustration_evaluation_no_criteria_half_points_baseline(text):
    score = re.search(r'([0-9]+(?:\.[05])?|\.[05])', text)
    if score:
        try:
            score = float(score.group())
        except Exception as e:
            score = 0.0
    else:
        score = 0.0
    return {"score": score}


def postprocess_fn_for_fragment_illustration_direct_preference_baseline(text):
    preference = re.search(r'(?:Image)? ?([1-2\?])', text)
    if preference:
        preference = preference.group(1).strip()
        if preference == "1":
            preference = "illustration1"
        elif preference == "2":
            preference = "illustration2"
        else:
            preference = "no-preference"
    else:
        print("No preference found in text: '{}'".format(text))
        preference = "no-preference"
    return {"preference": preference, "explanation": text}


def postprocess_fn_for_story2characters(text):
    # Regular expression pattern to match the format "- Name: Description"
    pattern = r'^- ([^:]+):\s*(.+)$'

    # Split the text into lines and process each line
    lines = text.strip().split('\n')
    characters = []

    for line in lines:
        match = re.match(pattern, line)
        if match:
            name = match.group(1).strip()
            description = match.group(2).strip()
            characters.append({
                "name": name,
                "description": description
            })

    return {"characters": characters}
