import os
import io
import json
import pandas
import tempfile
import requests
import inspect
import urllib.request
from PIL import Image
from io import BytesIO
import logging

logger = logging.getLogger(__name__)


def load_sheet_as_dataframe(sheet_name,
                            filter_conditions=None):
    rows = read_sheet(
        auth=config["google_auth"],
        spreadsheet_id=config["google_sheet_id"],
        sheet_name=sheet_name,
    )
    dataframe = pandas.DataFrame(
        [dict(list(zip(rows[0], row))) for row in rows[1:]])
    if filter_conditions:
        for condition in filter_conditions:
            dataframe = dataframe[dataframe.apply(condition, axis=1)]
    return dataframe


def append_fragmentation_job_item_to_file(folder,
                                          item_id,
                                          story,
                                          story_id,
                                          textgen_id,
                                          textgen_input_variables,
                                          textgen_postprocess_fn,
                                          fragments,
                                          data_tags):
    filepath = os.path.join(folder, "fragmentation_jobs.jsonl")
    item = {"id": item_id,
            "story": story,
            "story_id": story_id,
            "textgen_id": textgen_id,
            "textgen_input_variables": textgen_input_variables,
            "textgen_postprocess_fn": textgen_postprocess_fn,
            "fragments": fragments,
            "data_tags": data_tags}
    with open(filepath, "a") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
    logging.info("Appended item to {}".format(filepath))


def append_fragment_item_to_file(folder,
                                 item_id,
                                 story,
                                 story_id,
                                 fragmentation_id,
                                 position,
                                 fragment,
                                 data_tags):
    filepath = os.path.join(folder, "fragments.jsonl")
    item = {"id": item_id,
            "story": story,
            "story_id": story_id,
            "fragmentation_id": fragmentation_id,
            "position": position,
            "fragment": fragment,
            "data_tags": data_tags}
    with open(filepath, "a") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
    logging.info("Appended item to {}".format(filepath))


def append_description_item_to_file(folder,
                                    item_id,
                                    writer_alias,
                                    story_id,
                                    story,
                                    textgen_id,
                                    fragment_id,
                                    position,
                                    fragment,
                                    textgen_input_variables,
                                    textgen_postprocess_fn,
                                    description,
                                    description_type,
                                    data_tags):
    filepath = os.path.join(folder, "scene_descriptions.jsonl")
    item = {"id": item_id,
            "story_id": story_id,
            "story": story,
            "writer_alias": writer_alias,
            "textgen_id": textgen_id,
            "fragment_id": fragment_id,
            "position": position,
            "fragment": fragment,
            "textgen_input_variables": textgen_input_variables,
            "textgen_postprocess_fn": textgen_postprocess_fn,
            "description": description,
            "description_type": description_type,
            "data_tags": data_tags}
    with open(filepath, "a") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
    logging.info("Appended item to {}".format(filepath))


def append_textgen_item_to_file(folder,
                                item_id,
                                prompt_alias,
                                prompt,
                                model,
                                params,
                                output):
    filepath = os.path.join(folder, "textgen.jsonl")
    item = {"id": item_id,
            "prompt_alias": prompt_alias,
            "prompt": prompt,
            "model": model,
            "params": params,
            "output": output}
    with open(filepath, "a") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
    logging.info("Appended item to {}".format(filepath))


def append_imggen_item_to_file(folder,
                               item_id,
                               prompt,
                               model,
                               params,
                               output_urls):
    filepath = os.path.join(folder, "imggen.jsonl")
    item = {"id": item_id,
            "prompt": prompt,
            "model": model,
            "params": params,
            "output_urls": output_urls}
    with open(filepath, "a") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
    logging.info("Appended item to {}".format(filepath))


def append_illustration_item_to_file(folder,
                                     illustration_id,
                                     story_id,
                                     fragment_id,
                                     description_id,
                                     story,
                                     position,
                                     fragment,
                                     description,
                                     description_type,
                                     imggen_prompt_key,
                                     imggen_prompt_template,
                                     imggen_id,
                                     imggen_model,
                                     url,
                                     filename,
                                     data_tags,
                                     condition):

    image_bytes = requests.get(url).content
    image_dirpath = os.path.join(folder, "images")
    if not os.path.isdir(image_dirpath):
        os.mkdir(image_dirpath)
    image_filepath = os.path.join(image_dirpath, filename)
    # Claude requests are throwing error code 500 on webp images, so convert to png
    if url.endswith("webp"):
        image = Image.open(BytesIO(image_bytes))
        image = image.convert("RGBA")
        image.save(image_filepath)
    else:
        with open(image_filepath, 'wb') as f:
            f.write(image_bytes)
    logging.info("Saved image to {}".format(image_filepath))

    db_filepath = os.path.join(folder, "illustrations.jsonl")
    item = {"id": illustration_id,
            "story_id": story_id,
            "fragment_id": fragment_id,
            "description_id": description_id,
            "story": story,
            "position": position,
            "fragment": fragment,
            "description": description,
            "description_type": description_type,
            "imggen_prompt_key": imggen_prompt_key,
            "imggen_prompt_template": imggen_prompt_template,
            "imggen_id": imggen_id,
            "imggen_model": imggen_model,
            "url": url,
            "file": filename,
            "data_tags": data_tags,
            "condition": condition}

    with open(db_filepath, "a") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
    logging.info("Appended item to {}".format(db_filepath))


def append_criteria_item_to_file(folder,
                                 item_id,
                                 writer_alias,
                                 input_specifications,
                                 criteria_textgen_id,
                                 criteria,
                                 n_criteria,
                                 textgen_postprocess_fn):
    filepath = os.path.join(folder, "criteria.jsonl")
    item = {"id": item_id,
            "writer_alias": writer_alias,
            "textgen_id": criteria_textgen_id,
            "criteria": criteria,
            "n_criteria": n_criteria,
            "textgen_postprocess_fn": textgen_postprocess_fn}
    item.update({var_name: var_value for var_name, var_value
                 in input_specifications.items()})
    with open(filepath, "a") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
    logging.info("Appended item to {}".format(filepath))


def append_rating_item_to_file(folder,
                               illustration_id,
                               rater_alias,
                               input_specifications,
                               rating_textgen_id,
                               score,
                               textgen_postprocess_fn,
                               criteria_id=None,
                               criteria_response=None,
                               explanation=None,
                               data_tags=[]):
    filepath = os.path.join(folder, "ratings.jsonl")
    item = {"illustration_id": illustration_id,
            "rater_alias": rater_alias,
            "textgen_id": rating_textgen_id,
            "score": score,
            "textgen_postprocess_fn": textgen_postprocess_fn,
            "criteria_id": criteria_id,
            "criteria_response": criteria_response,
            "explanation": explanation,
            "data_tags": data_tags}
    item.update({var_name: var_value for var_name, var_value
                 in input_specifications.items()})
    with open(filepath, "a") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
    logging.info("Appended item to {}".format(filepath))


def append_preference_item_to_file(folder,
                                   illustration1_id,
                                   illustration2_id,
                                   rater_alias,
                                   rating_textgen_id,
                                   preference,
                                   textgen_input_variables,
                                   textgen_postprocess_fn,
                                   explanation=None,
                                   data_tags=[]):
    filepath = os.path.join(folder, "direct_preferences.jsonl")
    item = {"illustration1_id": illustration1_id,
            "illustration2_id": illustration2_id,
            "rater_alias": rater_alias,
            "textgen_id": rating_textgen_id,
            "preference": preference,
            "textgen_input_variables": textgen_input_variables,
            "textgen_postprocess_fn": textgen_postprocess_fn,
            "explanation": explanation,
            "data_tags": data_tags}
    with open(filepath, "a") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
    logging.info("Appended item to {}".format(filepath))
