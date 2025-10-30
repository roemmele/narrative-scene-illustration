import os
import json
import logging
import uuid
import time
import copy
from ipywidgets import IntProgress
from IPython.display import clear_output, HTML
from .utils import load_json
from .imggen import generate_images_on_replicate
from .textgen import generate_text, postprocess_text
from .embeddings import get_image_text_similarity
from .data_logging import (authorize_google, create_sheet,
                           append_fragmentation_job_item_to_file, append_fragment_item_to_file, append_description_item_to_file,
                           append_textgen_item_to_google, append_textgen_item_to_file,
                           append_imggen_item_to_google, append_imggen_item_to_file,
                           append_illustration_item_to_google, append_illustration_item_to_file,
                           append_rating_item_to_google, append_rating_item_to_file,
                           append_criteria_item_to_file, append_preference_item_to_file)
from .visualization import make_illustration_sequence_display

logger = logging.getLogger(__name__)

config = {}


def retrieve_prompt(prompts_file, prompt_name):
    prompts = load_json(prompts_file)
    entry = prompts[prompt_name]
    if type(entry["template"]) != str:
        entry["template"] = "".join(entry["template"])
    return entry


def story2summary(story):
    prompt = {**config["story2summary_prompt"],
              **{"input_values": {"story": story}}}
    rendered_prompt, output = generate_text(prompt=prompt,
                                            api_type=config["story2summary_api"],
                                            api_key=config["story2summary_api_key"],
                                            model=config["story2summary_model"],
                                            parameters=config["story2summary_model_params"])
    textgen_id = str(uuid.uuid4())
    summary = output

    if config["log_to_google_sheet"]:
        append_textgen_item_to_google(auth=config["google_auth"],
                                      spreadsheet_id=config["log_to_google_sheet"],
                                      item_id=textgen_id,
                                      prompt_alias=config["story2summary_prompt_name"],
                                      prompt=rendered_prompt,
                                      model=config["story2summary_model"],
                                      params=config["story2summary_model_params"],
                                      output=output)

    return summary


def story2fragments(story, story_id=None):
    prompt = {**config["story2fragments_prompt"],
              **{"input_values": {"story": story}}}
    rendered_prompt, output = generate_text(prompt=prompt,
                                            api_type=config["story2fragments_api"],
                                            api_key=config["story2fragments_api_key"],
                                            model=config["story2fragments_model"],
                                            parameters=config["story2fragments_model_params"])
    textgen_id = str(uuid.uuid4())
    fragmentation_id = str(uuid.uuid4())

    postprocessed_output = postprocess_text(text=output,
                                            fn_object=config["story2fragments_postprocess_fn"])
    fragments = postprocessed_output["fragments"]

    if config["log_to_google_sheet"]:
        append_textgen_item_to_google(auth=config["google_auth"],
                                      spreadsheet_id=config["log_to_google_sheet"],
                                      item_id=textgen_id,
                                      prompt_alias=config["story2fragments_prompt_name"],
                                      prompt=rendered_prompt,
                                      model=config["story2fragments_model"],
                                      params=config["story2fragments_model_params"],
                                      output=output)
    if config["save_outputs_to_folder"]:
        append_fragmentation_job_item_to_file(
            folder=config["save_outputs_to_folder"],
            item_id=fragmentation_id,
            story=story,
            story_id=story_id,
            textgen_id=textgen_id,
            textgen_input_variables=list(prompt["input_values"].keys()),
            textgen_postprocess_fn=config["story2fragments_postprocess_fn"],
            fragments=fragments,
            data_tags=config.get("data_tags", []))
        append_textgen_item_to_file(folder=config["save_outputs_to_folder"],
                                    item_id=textgen_id,
                                    prompt_alias=config["story2fragments_prompt_name"],
                                    prompt=rendered_prompt,
                                    model=config["story2fragments_model"],
                                    params=config["story2fragments_model_params"],
                                    output=output)

    fragment_items = []
    if fragments:
        for i, fragment in enumerate(fragments):
            fragment_id = str(uuid.uuid4())
            fragment_items.append({"id": fragment_id,
                                   "position": i + 1,
                                   "fragment": fragment,
                                   "fragmentation_id": fragmentation_id,
                                   "fragmentation_textgen_id": textgen_id})
            if config["save_outputs_to_folder"]:
                append_fragment_item_to_file(folder=config["save_outputs_to_folder"],
                                             item_id=fragment_id,
                                             story=story,
                                             story_id=story_id,
                                             fragmentation_id=fragmentation_id,
                                             position=i + 1,
                                             fragment=fragment,
                                             data_tags=config.get("data_tags", []))

    return fragment_items


def fragment2description(story_id,
                         story,
                         fragment_id,
                         fragment,
                         position):
    assert config["fragment2description_model"] and config["fragment2description_prompt"]
    prompt = {**config["fragment2description_prompt"],
              **{"input_values": {"story": story, "fragment": fragment}}}
    rendered_prompt, output = generate_text(prompt=prompt,
                                            api_type=config["fragment2description_api"],
                                            api_key=config["fragment2description_api_key"],
                                            model=config["fragment2description_model"],
                                            parameters=config["fragment2description_model_params"])

    postprocessed_output = postprocess_text(text=output,
                                            fn_object=config["fragment2description_postprocess_fn"])
    description = postprocessed_output.get("description", None)

    textgen_id = str(uuid.uuid4())
    description_id = str(uuid.uuid4())

    if config["log_to_google_sheet"]:
        append_textgen_item_to_google(auth=config["google_auth"],
                                      spreadsheet_id=config["log_to_google_sheet"],
                                      item_id=textgen_id,
                                      prompt_alias=config["fragment2description_prompt_name"],
                                      prompt=rendered_prompt,
                                      model=config["fragment2description_model"],
                                      params=config["fragment2description_model_params"],
                                      output=output)
    if config["save_outputs_to_folder"]:
        append_description_item_to_file(
            folder=config["save_outputs_to_folder"],
            item_id=description_id,
            writer_alias="{}_{}".format(config["fragment2description_model"],
                                        config["fragment2description_prompt_name"]),
            story_id=story_id,
            story=story,
            textgen_id=textgen_id,
            fragment_id=fragment_id,
            position=position,
            fragment=fragment,
            textgen_input_variables=list(prompt["input_values"].keys()),
            textgen_postprocess_fn=config["fragment2description_postprocess_fn"],
            description=description,
            description_type=config.get("description_type"),
            data_tags=config.get("data_tags", []))
        append_textgen_item_to_file(folder=config["save_outputs_to_folder"],
                                    item_id=textgen_id,
                                    prompt_alias=config["fragment2description_prompt_name"],
                                    prompt=rendered_prompt,
                                    model=config["fragment2description_model"],
                                    params=config["fragment2description_model_params"],
                                    output=output)

    return {"id": description_id, "textgen_id": textgen_id, "description": description}


def fragments2descriptions(fragmentation_id,
                           fragments,
                           positions):
    assert config["fragments2descriptions_model"] and config["fragments2descriptions_prompt"]
    prompt = {**config["fragments2descriptions_prompt"],
              **{"input_values": {"positions": positions, "fragments": fragments}}}
    rendered_prompt, output = generate_text(prompt=prompt,
                                            api_type=config["fragments2descriptions_api"],
                                            api_key=config["fragments2descriptions_api_key"],
                                            model=config["fragments2descriptions_model"],
                                            parameters=config["fragments2descriptions_model_params"])

    postprocessed_output = postprocess_text(text=output,
                                            fn_object=config["fragments2descriptions_postprocess_fn"])
    descriptions = postprocessed_output.get("descriptions", None)

    textgen_id = str(uuid.uuid4())

    if config["log_to_google_sheet"]:
        append_textgen_item_to_google(auth=config["google_auth"],
                                      spreadsheet_id=config["log_to_google_sheet"],
                                      item_id=textgen_id,
                                      prompt_alias=config["fragments2descriptions_prompt_name"],
                                      prompt=rendered_prompt,
                                      model=config["fragments2descriptions_model"],
                                      params=config["fragments2descriptions_model_params"],
                                      output=output)

    description_items = []
    if descriptions:
        for i, description in enumerate(descriptions):
            description_id = str(uuid.uuid4())
            description_items.append({"id": description_id,
                                      "description": description,
                                      "description_textgen_id": textgen_id})

    return description_items


def illustrationpair2preference(story, fragment, illustration1_id, illustration2_id, image1_path, image2_path):
    prompt = {**config["illustrationpair2preference_prompt"],
              **{"input_values": {"story": story, "fragment": fragment, "image1": image1_path, "image2": image2_path}}}
    rendered_prompt, output = generate_text(prompt=prompt,
                                            api_type=config["illustrationpair2preference_api"],
                                            api_key=config["illustrationpair2preference_api_key"],
                                            model=config["illustrationpair2preference_model"],
                                            parameters=config["illustrationpair2preference_model_params"])
    postprocessed_output = postprocess_text(text=output,
                                            fn_object=config["illustrationpair2preference_postprocess_fn"])
    preference = postprocessed_output.get("preference", None)
    explanation = postprocessed_output.get("explanation", None)

    textgen_id = str(uuid.uuid4())

    if config["save_outputs_to_folder"]:
        append_textgen_item_to_file(folder=config["save_outputs_to_folder"],
                                    item_id=textgen_id,
                                    prompt_alias=config["illustrationpair2preference_prompt_name"],
                                    prompt=rendered_prompt,
                                    model=config["illustrationpair2preference_model"],
                                    params=config["illustrationpair2preference_model_params"],
                                    output=output)
        append_preference_item_to_file(
            folder=config["save_outputs_to_folder"],
            illustration1_id=illustration1_id,
            illustration2_id=illustration2_id,
            rater_alias="{}_{}".format(config["illustrationpair2preference_model"],
                                       config["illustrationpair2preference_prompt_name"]),
            rating_textgen_id=textgen_id,
            preference=preference,
            textgen_input_variables=list(prompt["input_values"].keys()),
            explanation=explanation,
            textgen_postprocess_fn=config["illustrationpair2preference_postprocess_fn"],
            data_tags=config.get("data_tags", []))
    return textgen_id, preference, explanation


def illustration2rating(illustration_id, story, fragment, image_path, min_score, max_score):
    prompt = {**config["illustration2rating_prompt"],
              **{"input_values": {"story": story, "fragment": fragment, "image": image_path, "min_score": min_score, "max_score": max_score}}}
    rendered_prompt, output = generate_text(prompt=prompt,
                                            api_type=config["illustration2rating_api"],
                                            api_key=config["illustration2rating_api_key"],
                                            model=config["illustration2rating_model"],
                                            parameters=config["illustration2rating_model_params"],
                                            resize_images_to=config.get("resize_images_to", None))
    postprocessed_output = postprocess_text(text=output,
                                            fn_object=config["illustration2rating_postprocess_fn"])
    score = postprocessed_output.get("score", None)
    explanation = postprocessed_output.get("explanation", None)

    textgen_id = str(uuid.uuid4())

    if config["log_to_google_sheet"]:
        append_textgen_item_to_google(auth=config["google_auth"],
                                      spreadsheet_id=config["log_to_google_sheet"],
                                      item_id=textgen_id,
                                      prompt_alias=config["illustration2rating_prompt_name"],
                                      prompt=rendered_prompt,
                                      model=config["illustration2rating_model"],
                                      params=config["illustration2rating_model_params"],
                                      output=output)
        append_rating_item_to_google(auth=config["google_auth"],
                                     spreadsheet_id=config["log_to_google_sheet"],
                                     illustration_id=illustration_id,
                                     rater_alias="{}_{}".format(config["illustration2rating_model"],
                                                                config["illustration2rating_prompt_name"]),
                                     rating_textgen_id=textgen_id,
                                     score=score,
                                     explanation=explanation)
    if config["save_outputs_to_folder"]:
        append_textgen_item_to_file(folder=config["save_outputs_to_folder"],
                                    item_id=textgen_id,
                                    prompt_alias=config["illustration2rating_prompt_name"],
                                    prompt=rendered_prompt,
                                    model=config["illustration2rating_model"],
                                    params=config["illustration2rating_model_params"],
                                    output=output)
        append_rating_item_to_file(
            folder=config["save_outputs_to_folder"],
            illustration_id=illustration_id,
            rater_alias="{}_{}".format(config["illustration2rating_model"],
                                       config["illustration2rating_prompt_name"]),
            rating_textgen_id=textgen_id,
            score=score,
            textgen_input_variables=list(prompt["input_values"].keys()),
            explanation=explanation,
            textgen_postprocess_fn=config["illustration2rating_postprocess_fn"],
            data_tags=config.get("data_tags", []))
    return textgen_id, score, explanation


def illustration2clipscore(illustration_id,
                           description_text,
                           description_specifications,
                           image_path):
    score = get_image_text_similarity(image_path=image_path,
                                      text=description_text,
                                      api_key=config["illustration2clipscore_api_key"],
                                      api_type=config["illustration2clipscore_api"],
                                      model=config["illustration2clipscore_model"],
                                      model_url=config.get("illustration2clipscore_model_url"))
    if config.get("save_outputs_to_folder", None):
        append_rating_item_to_file(
            folder=config["save_outputs_to_folder"],
            illustration_id=illustration_id,
            rater_alias="{}_{}_{}_{}".format("clip_score",
                                             config["illustration2clipscore_model"],
                                             description_specifications["description_key"],
                                             description_specifications.get("writer_alias", "")),
            input_specifications={**description_specifications,
                                  "image": image_path},
            rating_textgen_id=None,
            score=score,
            textgen_postprocess_fn=None,
            data_tags=config.get("data_tags", []))
    return score


def criteria2rating(illustration_id,
                    criteria_id,
                    criteria_textgen_id,
                    criteria,
                    image_path,
                    story=None,
                    fragment=None,
                    resize_images_to=None):
    prompt = {**config["criteria2rating_prompt"],
              **{"input_values": {"criteria": criteria, "image": image_path, "max_score": float(len(criteria)), "story": story, "fragment": fragment}}}
    rendered_prompt, output = generate_text(prompt=prompt,
                                            api_type=config["criteria2rating_api"],
                                            api_key=config["criteria2rating_api_key"],
                                            model=config["criteria2rating_model"],
                                            parameters=config["criteria2rating_model_params"],
                                            resize_images_to=config.get("resize_images_to", None))
    if output is None:
        raise Exception("Text generation failed")

    textgen_id = str(uuid.uuid4())

    postprocessed_output = postprocess_text(text=output,
                                            fn_object=config["criteria2rating_postprocess_fn"])
    score = postprocessed_output.get("score", None)
    criteria_response = postprocessed_output.get("criteria_response", None)

    if config["log_to_google_sheet"]:
        append_textgen_item_to_google(auth=config["google_auth"],
                                      spreadsheet_id=config["log_to_google_sheet"],
                                      item_id=textgen_id,
                                      prompt_alias=config["criteria2rating_prompt_name"],
                                      prompt=rendered_prompt,
                                      model=config["criteria2rating_model"],
                                      params=config["criteria2rating_model_params"],
                                      output=output)
        append_rating_item_to_google(auth=config["google_auth"],
                                     spreadsheet_id=config["log_to_google_sheet"],
                                     illustration_id=illustration_id,
                                     rater_alias="{}_{}".format(config["criteria2rating_model"],
                                                                config["criteria2rating_prompt_name"]),
                                     rating_textgen_id=textgen_id,
                                     score=score,
                                     criteria_textgen_id=criteria_textgen_id,
                                     criteria_response=criteria_response)
    if config["save_outputs_to_folder"]:
        append_textgen_item_to_file(folder=config["save_outputs_to_folder"],
                                    item_id=textgen_id,
                                    prompt_alias=config["criteria2rating_prompt_name"],
                                    prompt=rendered_prompt,
                                    model=config["criteria2rating_model"],
                                    params=config["criteria2rating_model_params"],
                                    output=output)
        append_rating_item_to_file(
            folder=config["save_outputs_to_folder"],
            illustration_id=illustration_id,
            rater_alias="{}_{}".format(config["criteria2rating_model"],
                                       config["criteria2rating_prompt_name"]),
            input_specifications=prompt["input_values"],
            rating_textgen_id=textgen_id,
            score=score,
            textgen_postprocess_fn=config["criteria2rating_postprocess_fn"],
            criteria_id=criteria_id,
            criteria_response=criteria_response,
            data_tags=config.get("data_tags", []))
    return textgen_id, score, criteria_response


def filter_images_to_top_rated_variant(illustration):
    scores = [image["score"] for image in illustration["images"]]
    top_score = max(scores)
    top_score_index = scores.index(top_score)
    illustration["images"] = [illustration["images"][top_score_index]]
    logger.info("Filtered illustration to top-rated variant with score = {}/{}".format(
        top_score, illustration["rating_max_score"]))


def fragment2criteria(story,
                      fragment_id,
                      fragment,
                      position):
    prompt = {**config["fragment2criteria_prompt"],
              **{"input_values": {"story": story, "fragment": fragment, "position": position}}}
    rendered_prompt, output = generate_text(prompt=prompt,
                                            api_type=config["fragment2criteria_api"],
                                            api_key=config["fragment2criteria_api_key"],
                                            model=config["fragment2criteria_model"],
                                            parameters=config["fragment2criteria_model_params"])
    textgen_id = str(uuid.uuid4())
    criteria_id = str(uuid.uuid4())

    postprocessed_output = postprocess_text(text=output,
                                            fn_object=config["fragment2criteria_postprocess_fn"])
    criteria = postprocessed_output.get("criteria", None)

    if config["log_to_google_sheet"]:
        append_textgen_item_to_google(auth=config["google_auth"],
                                      spreadsheet_id=config["log_to_google_sheet"],
                                      item_id=textgen_id,
                                      prompt_alias=config["fragment2criteria_prompt_name"],
                                      prompt=rendered_prompt,
                                      model=config["fragment2criteria_model"],
                                      params=config["fragment2criteria_model_params"],
                                      output=output)
    if config["save_outputs_to_folder"]:
        append_textgen_item_to_file(folder=config["save_outputs_to_folder"],
                                    item_id=textgen_id,
                                    prompt_alias=config["fragment2criteria_prompt_name"],
                                    prompt=rendered_prompt,
                                    model=config["fragment2criteria_model"],
                                    params=config["fragment2criteria_model_params"],
                                    output=output)
        append_criteria_item_to_file(
            folder=config["save_outputs_to_folder"],
            item_id=criteria_id,
            writer_alias="{}_{}".format(config["fragment2criteria_model"],
                                        config["fragment2criteria_prompt_name"]),
            input_specifications={"story": story,
                                  "fragment": fragment,
                                  "fragment_id": fragment_id},
            criteria_textgen_id=textgen_id,
            criteria=criteria,
            n_criteria=len(criteria),
            textgen_postprocess_fn=config["fragment2criteria_postprocess_fn"])
    return criteria_id, textgen_id, criteria


def caption2criteria(caption, caption_id):
    prompt = {**config["caption2criteria_prompt"],
              **{"input_values": {"caption": caption}}}
    rendered_prompt, output = generate_text(prompt=prompt,
                                            api_type=config["caption2criteria_api"],
                                            api_key=config["caption2criteria_api_key"],
                                            model=config["caption2criteria_model"],
                                            parameters=config["caption2criteria_model_params"])
    textgen_id = str(uuid.uuid4())
    criteria_id = str(uuid.uuid4())

    postprocessed_output = postprocess_text(text=output,
                                            fn_object=config["caption2criteria_postprocess_fn"])
    criteria = postprocessed_output.get("criteria", None)

    if config["log_to_google_sheet"]:
        append_textgen_item_to_google(auth=config["google_auth"],
                                      spreadsheet_id=config["log_to_google_sheet"],
                                      item_id=textgen_id,
                                      prompt_alias=config["caption2criteria_prompt_name"],
                                      prompt=rendered_prompt,
                                      model=config["caption2criteria_model"],
                                      params=config["caption2criteria_model_params"],
                                      output=output)
    if config["save_outputs_to_folder"]:
        append_textgen_item_to_file(folder=config["save_outputs_to_folder"],
                                    item_id=textgen_id,
                                    prompt_alias=config["caption2criteria_prompt_name"],
                                    prompt=rendered_prompt,
                                    model=config["caption2criteria_model"],
                                    params=config["caption2criteria_model_params"],
                                    output=output)
        append_criteria_item_to_file(
            folder=config["save_outputs_to_folder"],
            item_id=criteria_id,
            writer_alias="{}_{}".format(config["caption2criteria_model"],
                                        config["caption2criteria_prompt_name"]),
            input_specifications={"caption": caption,
                                  "caption_id": caption_id},
            criteria_textgen_id=textgen_id,
            criteria=criteria,
            n_criteria=len(criteria),
            textgen_postprocess_fn=config["caption2criteria_postprocess_fn"])
    return criteria_id, textgen_id, criteria


def fragments2criterias(fragmentation_id,
                        fragments,
                        positions):
    prompt = {**config["fragments2criterias_prompt"],
              **{"input_values": {"fragments": fragments, "positions": positions}}}
    rendered_prompt, output = generate_text(prompt=prompt,
                                            api_type=config["fragments2criterias_api"],
                                            api_key=config["fragments2criterias_api_key"],
                                            model=config["fragments2criterias_model"],
                                            parameters=config["fragments2criterias_model_params"])
    textgen_id = str(uuid.uuid4())

    postprocessed_output = postprocess_text(text=output,
                                            fn_object=config["fragments2criterias_postprocess_fn"])
    criterias = postprocessed_output.get("criterias", None)

    if config["log_to_google_sheet"]:
        append_textgen_item_to_google(auth=config["google_auth"],
                                      spreadsheet_id=config["log_to_google_sheet"],
                                      item_id=textgen_id,
                                      prompt_alias=config["fragments2criterias_prompt_name"],
                                      prompt=rendered_prompt,
                                      model=config["fragments2criterias_model"],
                                      params=config["fragments2criterias_model_params"],
                                      output=output)
    # if config["save_outputs_to_folder"]:
    #     append_textgen_item_to_file(folder=config["save_outputs_to_folder"],
    #                                 item_id=textgen_id,
    #                                 prompt_alias=config["fragment2criteria_prompt_name"],
    #                                 prompt=rendered_prompt,
    #                                 model=config["fragment2criteria_model"],
    #                                 params=config["fragment2criteria_model_params"],
    #                                 output=output)
    #     append_criteria_item_to_file(
    #         folder=config["save_outputs_to_folder"],
    #         item_id=criteria_id,
    #         story=story,
    #         fragment=fragment,
    #         fragment_id=fragment_id,
    #         writer_alias="{}_{}".format(config["fragment2criteria_model"],
    #                                     config["fragment2criteria_prompt_name"]),
    #         criteria_textgen_id=textgen_id,
    #         criteria=criteria,
    #         n_criteria=len(criteria),
    #         textgen_input_variables=list(prompt["input_values"].keys()),
    #         textgen_postprocess_fn=config["fragment2criteria_postprocess_fn"])
    criteria_items = []
    if criterias:
        for i, criteria in enumerate(criterias):
            criteria_id = str(uuid.uuid4())
            criteria_items.append({"id": criteria_id,
                                   "criteria": criteria,
                                   "criteria_textgen_id": textgen_id})
    return criteria_items


def imggenprompt2images(illustration_specs,
                        imggen_params={},
                        return_n_images=1,
                        max_attempts=2,
                        wait_secs=3,
                        progress_widget=None):
    imggen_id = str(uuid.uuid4())
    prompt = illustration_specs[config["imggen_prompt_key"]]
    image_urls = []
    for image_i in range(return_n_images):
        url = generate_images_on_replicate(prompt=prompt,
                                           api_key=config["replicate_api_key"],
                                           model=config["imggen_model"],
                                           parameters=imggen_params)
        if type(url) == str:
            image_urls.append(url)
        else:
            image_urls.extend(url)
    if not image_urls:
        raise Exception("Image generation failed")

    if config["log_to_google_sheet"]:
        append_imggen_item_to_google(auth=config["google_auth"],
                                     spreadsheet_id=config["log_to_google_sheet"],
                                     item_id=imggen_id,
                                     prompt=prompt,
                                     model=config["imggen_model"],
                                     params=imggen_params,
                                     output_urls=image_urls)
    if config["save_outputs_to_folder"]:
        append_imggen_item_to_file(folder=config["save_outputs_to_folder"],
                                   item_id=imggen_id,
                                   prompt=prompt,
                                   model=config["imggen_model"],
                                   params=imggen_params,
                                   output_urls=image_urls)
    image_urls = image_urls[:return_n_images]

    illustration_ids = []
    filenames = []
    for i, url in enumerate(image_urls):
        illustration_id = str(uuid.uuid4())
        illustration_ids.append(illustration_id)
        if config["log_to_google_sheet"]:
            append_illustration_item_to_google(
                auth=config["google_auth"],
                spreadsheet_id=config["log_to_google_sheet"],
                illustration_id=illustration_id,
                fragmentation_textgen_id=illustration_specs.get(
                    "fragmentation_textgen_id"),
                description_textgen_id=illustration_specs.get(
                    "description_textgen_id"),
                story=illustration_specs.get("story"),
                position=illustration_specs.get("position"),
                fragment=illustration_specs.get("fragment"),
                description=illustration_specs.get("description"),
                imggen_id=imggen_id,
                url=url,
                data_tags=config.get("data_tags", None),
                condition=config.get("condition", None))
        if config["save_outputs_to_folder"]:
            filetype = url.split(".")[-1]
            if filetype == "webp":
                filetype = "png"
            filename = "{}.{}".format(illustration_id, filetype)
            filenames.append(filename)
            append_illustration_item_to_file(
                folder=config["save_outputs_to_folder"],
                illustration_id=illustration_id,
                story_id=illustration_specs.get(
                    "story_id", None),
                fragment_id=illustration_specs.get("fragment_id"),
                description_id=illustration_specs.get("description_id", None),
                story=illustration_specs.get("story"),
                position=illustration_specs.get("position"),
                fragment=illustration_specs.get("fragment"),
                description=illustration_specs.get("description", None),
                description_type=illustration_specs.get(
                    "description_type", None),
                imggen_prompt_key=illustration_specs.get(
                    "imggen_prompt_key", None),
                imggen_prompt_template=illustration_specs.get(
                    "imggen_prompt_template", None),
                imggen_id=imggen_id,
                imggen_model=config["imggen_model"],
                url=url,
                filename=filename,
                data_tags=config.get("data_tags", None),
                condition=config.get("condition", None))
    return imggen_id, image_urls, illustration_ids, filenames


def caption2instruction(caption):
    assert config["caption2instruction_model"] and config["caption2instruction_prompt"]
    prompt = {**config["caption2instruction_prompt"],
              **{"input_values": {"caption": caption}}}
    rendered_prompt, output = generate_text(prompt=prompt,
                                            api_type=config["caption2instruction_api"],
                                            api_key=config["caption2instruction_api_key"],
                                            model=config["caption2instruction_model"],
                                            parameters=config["caption2instruction_model_params"])

    postprocessed_output = postprocess_text(text=output,
                                            fn_object=config["caption2instruction_postprocess_fn"])
    instruction = postprocessed_output.get("instruction", None)

    textgen_id = str(uuid.uuid4())

    if config["log_to_google_sheet"]:
        append_textgen_item_to_google(auth=config["google_auth"],
                                      spreadsheet_id=config["log_to_google_sheet"],
                                      item_id=textgen_id,
                                      prompt_alias=config["caption2instruction_prompt_name"],
                                      prompt=rendered_prompt,
                                      model=config["caption2instruction_model"],
                                      params=config["caption2instruction_model_params"],
                                      output=output)

    return textgen_id, instruction


def caption2improvedcaption(caption,
                            criteria_response):
    assert config["caption2improvedcaption_model"] and config["caption2improvedcaption_prompt"]
    unfulfilled_criteria = ["- {}".format(" ".join(criterion.split(" ")[1:]).strip())
                            for criterion in criteria_response if '✗' in criterion]
    prompt = {**config["caption2improvedcaption_prompt"],
              **{"input_values": {"original_caption": caption, "unfulfilled_criteria": unfulfilled_criteria}}}
    rendered_prompt, output = generate_text(prompt=prompt,
                                            api_type=config["caption2improvedcaption_api"],
                                            api_key=config["caption2improvedcaption_api_key"],
                                            model=config["caption2improvedcaption_model"],
                                            parameters=config["caption2improvedcaption_model_params"])

    postprocessed_output = postprocess_text(text=output,
                                            fn_object=config["caption2improvedcaption_postprocess_fn"])
    improved_caption = postprocessed_output.get("improved_caption", None)

    improved_caption_id = str(uuid.uuid4())
    textgen_id = str(uuid.uuid4())

    if config["log_to_google_sheet"]:
        append_textgen_item_to_google(auth=config["google_auth"],
                                      spreadsheet_id=config["log_to_google_sheet"],
                                      item_id=textgen_id,
                                      prompt_alias=config["caption2improvedcaption_prompt_name"],
                                      prompt=rendered_prompt,
                                      model=config["caption2improvedcaption_model"],
                                      params=config["caption2improvedcaption_model_params"],
                                      output=output)
    # if config["save_outputs_to_folder"]:
    #     append_caption_item_to_file(
    #         folder=config["save_outputs_to_folder"],
    #         item_id=caption_id,
    #         story=story,
    #         textgen_id=textgen_id,
    #         fragment_id=fragment_id,
    #         position=position,
    #         fragment=fragment,
    #         textgen_input_variables=list(prompt["input_values"].keys()),
    #         textgen_postprocess_fn=config["fragment2caption_postprocess_fn"],
    #         caption=caption,
    #         data_tags=config.get("data_tags", []))
    #     append_textgen_item_to_file(folder=config["save_outputs_to_folder"],
    #                                 item_id=textgen_id,
    #                                 prompt_alias=config["fragment2caption_prompt_name"],
    #                                 prompt=rendered_prompt,
    #                                 model=config["fragment2caption_model"],
    #                                 params=config["fragment2caption_model_params"],
    #                                 output=output)

    return improved_caption_id, textgen_id, improved_caption


def story2illustration_sequence(story=None,
                                cref_url=None,
                                sref_url=None,
                                progress_widget=None,
                                output_widget=None,
                                init_sequence=None,
                                do_improve=False):
    logger.info("Called story2illustration_sequence()")

    if init_sequence:
        assert all(illustr["fragment"] for illustr in init_sequence)
        sequence = [illustr for illustr in init_sequence]
        if do_improve:
            for illustr in sequence:
                illustr["criteria_response"] = illustr["images"][0]["criteria_response"]
                illustr["images"] = [{"id": None, "imggen_id": None, "url": None}
                                     for i in range(config["n_variants_per_fragment"])]
    else:
        sequence = initialize_illustration_sequence(story,
                                                    progress_widget=progress_widget)

    imggen_params = {k: v for k, v in config.get("imggen_params", {}).items()}

    if output_widget:
        with output_widget:
            illustration_display = make_illustration_sequence_display(
                illustration_sequence=sequence,
                **config.get("display_settings", {}))
            output_widget.clear_output(wait=True)
            display(illustration_display)

    for i, illustration in enumerate(sequence):

        if do_improve:
            improved_caption_id, improved_caption_textgen_id, improved_caption = caption2improvedcaption(caption=illustration["caption"],
                                                                                                         criteria_response=illustration["criteria_response"])
            illustration["caption"] = improved_caption
        else:
            if config.get("criteria2rating_prompt", None) and not illustration.get("criteria", None):
                result = fill_in_criteria(illustration,
                                          history=sequence[:i] if config["fragment2criteria_prompt"].get("use_history", False) else None)
                if result["status"] == "failed":
                    return sequence

            if not illustration.get("description", None):
                result = fill_in_description(illustration=illustration,
                                             sequence_length=len(sequence),
                                             progress_widget=progress_widget)
                if result["status"] == "failed":
                    return sequence

            if config.get("caption2instruction_prompt", None) and not illustration.get("instruction", None):
                result = fill_in_instruction(illustration=illustration,
                                             sequence_length=len(sequence),
                                             progress_widget=progress_widget)
                if result["status"] == "failed":
                    return sequence

        if not illustration.get("images", None) or not all(image["url"] for image in illustration["images"]):
            result = fill_in_images(illustration=illustration,
                                    imggen_params=imggen_params,
                                    sequence_length=len(sequence),
                                    progress_widget=progress_widget)
            if result["status"] == "failed":
                return sequence

        if config.get("illustration2rating_prompt", None) or config.get("criteria2rating_prompt", None):
            result = fill_in_ratings(illustration=illustration,
                                     sequence_length=len(sequence),
                                     progress_widget=progress_widget)
            if result["status"] == "failed":
                return sequence
            if config.get("display_top_rated_variant", False):
                filter_images_to_top_rated_variant(illustration)

        if output_widget:
            with output_widget:
                illustration_display = make_illustration_sequence_display(
                    illustration_sequence=sequence,
                    **config.get("display_settings", {}))
                output_widget.clear_output(wait=True)
                display(illustration_display)

    if progress_widget:
        progress_widget.description = "Completed"
        progress_widget.value += 1

    return sequence


def initialize_illustration_sequence(story,
                                     story_id=None,
                                     progress_widget=None):

    if progress_widget:
        progress_widget.value = 0
        progress_widget.description = "Fragmentation"

    fragment_items = story2fragments(story=story, story_id=story_id)
    if progress_widget:
        progress_widget.value += 1

    sequence = []
    for fragment_item in fragment_items:
        item = {"story": story,
                "position": fragment_item["position"],
                "fragment": fragment_item["fragment"],
                "fragment_id": fragment_item["id"],
                "fragmentation_textgen_id": fragment_item["fragmentation_textgen_id"],
                "data_tags": config.get("data_tags", []),
                "images": [{"id": None, "imggen_id": None, "url": None} for i in range(config["n_variants_per_fragment"])]
                }
        sequence.append(item)

    if config.get("fragments2descriptions_prompt_name", None):
        if progress_widget:
            progress_widget.value = 1
            progress_widget.description = "Description generation"
        description_items = fragments2descriptions(
            fragmentation_id=fragment_items[0]["fragmentation_id"],
            fragments=[item["fragment"] for item in fragment_items],
            positions=[item["position"] for item in fragment_items])
        for seq_item, description_item in zip(sequence, description_items):
            seq_item.update({"description": description_item["description"],
                             "description_id": description_item["id"],
                             "description_textgen_id": description_item["description_textgen_id"],
                             })

    if config.get("fragments2criterias_prompt_name", None):
        if progress_widget:
            progress_widget.value = 1
            progress_widget.description = "Criteria generation"
        criteria_items = fragments2criterias(
            fragmentation_id=fragment_items[0]["fragmentation_id"],
            fragments=[item["fragment"] for item in fragment_items],
            positions=[item["position"] for item in fragment_items])
        for seq_item, criteria_item in zip(sequence, criteria_items):
            seq_item.update({"criteria": criteria_item["criteria"],
                             "n_criteria": len(criteria_item["criteria"]),
                             "criteria_id": criteria_item["id"],
                             "criteria_textgen_id": criteria_item["criteria_textgen_id"],
                             })

    return sequence


def fill_in_criteria(illustration,
                     history=None,
                     sequence_length=None,
                     progress_widget=None):
    if progress_widget:
        if sequence_length:
            progress_widget.description = "Criteria generation for fragment {}/{}".format(
                illustration["position"], sequence_length)
        else:
            progress_widget.description = "Criteria generation for fragment {}".format(
                illustration["position"])

    try:
        criteria_id, criteria_textgen_id, criteria = fragment2criteria(story=illustration["story"],
                                                                       fragment_id=illustration["fragment_id"],
                                                                       fragment=illustration["fragment"],
                                                                       position=illustration["position"],
                                                                       history=history)
    except Exception as e:
        if isinstance(e, KeyboardInterrupt):
            raise
        print("Error - failed to complete criteria generation! Error type = {}, message = {}".format(type(e).__name__, e))
        return {"status": "failed"}

    illustration.update({"criteria_id": criteria_id,
                         "criteria_textgen_id": criteria_textgen_id,
                         "criteria": criteria,
                         "n_criteria": len(criteria)})
    if progress_widget:
        progress_widget.value += 1

    return {"status": "success"}


def fill_in_description(illustration,
                        sequence_length=None,
                        progress_widget=None):
    if progress_widget:
        if sequence_length:
            progress_widget.description = "Description generation for fragment {}/{}".format(
                illustration["position"], sequence_length)
        else:
            progress_widget.description = "Description generation for fragment {}".format(
                illustration["position"])
    try:
        description_item = fragment2description(story_id=illustration.get("story_id", None),
                                                story=illustration["story"],
                                                fragment_id=illustration["fragment_id"],
                                                fragment=illustration["fragment"],
                                                position=illustration["position"])
    except Exception as e:
        if isinstance(e, KeyboardInterrupt):
            raise
        print("Error - failed to complete description generation! Error type = {}, message = {}".format(type(e).__name__, e))
        return {"status": "failed"}

    illustration.update({"description": description_item["description"],
                         "description_id": description_item["id"],
                         "description_textgen_id": description_item["textgen_id"]})

    if progress_widget:
        progress_widget.value += 1

    return {"status": "success"}


def fill_in_instruction(illustration,
                        sequence_length=None,
                        progress_widget=None):
    if progress_widget:
        if sequence_length:
            progress_widget.description = "Instruction generation for fragment {}/{}".format(
                illustration["position"], sequence_length)
        else:
            progress_widget.description = "Instruction generation for fragment {}".format(
                illustration["position"])
    try:
        instruction_textgen_id, instruction = caption2instruction(
            caption=illustration["caption"])
    except Exception as e:
        if isinstance(e, KeyboardInterrupt):
            raise
        print("Error - failed to complete instruction generation! Error type = {}, message = {}".format(type(e).__name__, e))
        return {"status": "failed"}

    illustration.update({"instruction": instruction,
                         "instruction_textgen_id": instruction_textgen_id})

    if progress_widget:
        progress_widget.value += 1

    return {"status": "success"}


def fill_in_images(illustration,
                   imggen_params={},
                   sequence_length=None,
                   progress_widget=None):

    if progress_widget:
        if sequence_length:
            progress_widget.description = "Image generation for fragment {}/{}".format(
                illustration["position"], sequence_length)
        else:
            progress_widget.description = "Image generation for fragment {}".format(
                illustration["position"])
    try:
        imggen_id, image_urls, illustration_ids, filenames = imggenprompt2images(illustration_specs=illustration,
                                                                                 imggen_params=imggen_params,
                                                                                 return_n_images=config["n_variants_per_fragment"],
                                                                                 progress_widget=progress_widget)
        if not illustration.get("images", None):
            illustration["images"] = [{}] * len(image_urls)
        for i, (url, illustration_id) in enumerate(zip(image_urls, illustration_ids)):
            illustration["images"][i].update({"id": illustration_id,
                                              "imggen_id": imggen_id,
                                              "url": url})
    except Exception as e:
        if isinstance(e, KeyboardInterrupt):
            raise
        print("Error - failed to complete image generation! Error type = {}, message = {}".format(type(e).__name__, e))
        return {"status": "failed"}

    if progress_widget:
        progress_widget.value += 1

    return {"status": "success"}


def fill_in_ratings(illustration,
                    sequence_length=None,
                    progress_widget=None):

    if progress_widget:
        if sequence_length:
            progress_widget.description = "Image rating for fragment {}/{}".format(
                illustration["position"], sequence_length)
        else:
            progress_widget.description = "Image rating for fragment {}".format(
                illustration["position"])

    for i, image in enumerate(illustration["images"]):
        if config.get("images_server", None):
            image_path = "{}{}{}".format(
                config["images_server"],
                "/" if not config["images_server"].endswith("/") else "",
                image["file"])
        else:
            image_path = (os.path.join(config["save_outputs_to_folder"], "images", image["file"])
                          if "file" in image else image["url"])

        try:
            if config.get("criteria2rating_model", None):
                rating_textgen_id, score, criteria_response = criteria2rating(
                    illustration_id=image["id"],
                    criteria_id=illustration["criteria_id"],
                    criteria_textgen_id=illustration["criteria_textgen_id"],
                    criteria=illustration["criteria"],
                    image_path=image_path)
                illustration["rating_min_score"] = 0
                illustration["rating_max_score"] = illustration["n_criteria"]
                explanation = "\n".join(criteria_response)
            else:
                assert "illustration2rating_model" in config
                if "rating_min_score" not in illustration:
                    illustration["rating_min_score"] = config["illustration2rating_min_score"]
                if "rating_max_score" not in illustration:
                    illustration["rating_max_score"] = config["illustration2rating_max_score"]
                rating_textgen_id, score, explanation = illustration2rating(
                    illustration_id=image["id"],
                    story=illustration["story"],
                    fragment=illustration["fragment"],
                    image_path=image_path,
                    min_score=illustration["rating_min_score"],
                    max_score=illustration["rating_max_score"])
        except Exception as e:
            if isinstance(e, KeyboardInterrupt):
                raise
            print("Error - failed to complete ratings generation! Error type = {}, message = {}".format(type(e).__name__, e))
            return {"status": "failed"}

        illustration["images"][i].update({"rating_textgen_id": rating_textgen_id,
                                          "score": score,
                                          "max_score": illustration["rating_max_score"],
                                          "criteria_response": criteria_response if config.get("criteria2rating_model", None) else None,
                                          "explanation": explanation})

    if progress_widget:
        progress_widget.value += 1

    return {"status": "success"}


def initialize(config_file="./config.json",
               credentials_file="./credentials.json"):
    global config
    config_file = os.path.realpath(config_file)
    credentials_file = os.path.realpath(credentials_file)
    config.update(load_json(filepath=config_file))
    config.update(load_json(filepath=credentials_file))

    if "prompts_file" in config:
        assert os.path.exists(config["prompts_file"])
        config["prompts_file"] = os.path.realpath(config["prompts_file"])

    tasks = [attribute.split("_prompt_name")[0]
             for attribute in config if attribute.endswith("_prompt_name")]

    for task in tasks:
        if config.get("{}_prompt_name".format(task)):
            config["{}_prompt".format(task)] = retrieve_prompt(prompts_file=config["prompts_file"],
                                                               prompt_name=config["{}_prompt_name".format(task)])

        assert "{}_model".format(task) in config
        assert "{}_api".format(
            task) in config, "Must specify api type for each task in config"
        if config["{}_api".format(task)] == "anthropic":
            config["{}_api_key".format(task)] = config["anthropic_api_key"]
        elif config["{}_api".format(task)] == "openai":
            config["{}_api_key".format(task)] = config["openai_api_key"]
        elif config["{}_api".format(task)] == "replicate":
            config["{}_api_key".format(task)] = config["replicate_api_key"]
        elif config["{}_api".format(task)] == "huggingface":
            config["{}_api_key".format(task)] = config["huggingface_api_key"]
        elif config["{}_api".format(task)] == "together":
            config["{}_api_key".format(task)] = config["together_api_key"]
        elif config["{}_api".format(task)] == "mistralai":
            config["{}_api_key".format(task)] = config["mistralai_api_key"]

    config["log_to_google_sheet"] = config.get("log_to_google_sheet", None)
    if config["log_to_google_sheet"]:
        config["google_auth"] = authorize_google(credentials_file)

    config["save_outputs_to_folder"] = config.get(
        "save_outputs_to_folder", None)
    if config["save_outputs_to_folder"]:
        config["save_outputs_to_folder"] = os.path.realpath(
            config["save_outputs_to_folder"])
        if not os.path.exists(config["save_outputs_to_folder"]):
            os.makedirs(config["save_outputs_to_folder"])

    if "load_inputs_from_file" in config:
        config["load_inputs_from_file"] = os.path.realpath(
            config["load_inputs_from_file"])
        assert os.path.exists(config["load_inputs_from_file"])

    return config
