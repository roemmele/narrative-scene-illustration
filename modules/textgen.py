import anthropic
import openai
import logging
import re
import huggingface_hub
import replicate
import copy
import time
import together
import numpy
import json
import mistralai
import base64
import requests
from jinja2 import Environment, StrictUndefined
from .utils import encode_image_from_url, encode_image_from_file, get_media_type
from . import textgen_postprocess

logger = logging.getLogger(__name__)


def render_text_prompt(prompt):
    prompt = copy.deepcopy(prompt)

    template = prompt["template"]
    exemplars = prompt.get("exemplars", [])
    history = prompt.get("history", [])
    variables = prompt["variables"]

    input_values = {var_name: value for var_name, value
                    in prompt["input_values"].items() if var_name in variables}
    prompt_values = {**input_values, **{"exemplars": exemplars,
                                        "history": history}}

    rendered_prompt = Environment(undefined=StrictUndefined).from_string(template).render(
        **prompt_values, zip=zip)
    logging.info("Rendered prompt:'{}…'".format(rendered_prompt[:100]))
    return rendered_prompt


def render_multimodal_prompt(prompt,
                             api_type,
                             image_signifier_start="<IMAGE>",
                             image_signifier_end="</IMAGE>"):
    prompt = copy.deepcopy(prompt)
    template = prompt["template"]
    exemplars = prompt.get("exemplars", [])
    variables = prompt["variables"]
    for exemplar in exemplars:
        for var_name in exemplar:
            if variables[var_name]["type"] == "image":
                exemplar[var_name] = "{}{}{}".format(
                    image_signifier_start, exemplar[var_name], image_signifier_end)
    input_values = {var_name: value for var_name, value
                    in prompt["input_values"].items() if var_name in variables}
    for var_name in input_values:
        if variables[var_name]["type"] == "image":
            input_values[var_name] = "{}{}{}".format(
                image_signifier_start, input_values[var_name], image_signifier_end)
    prompt_values = {**input_values, **{"exemplars": exemplars}}
    prompt = Environment(undefined=StrictUndefined).from_string(template).render(
        **prompt_values, zip=zip)
    rendered_prompt = []
    sections = re.split(r"({}\S+{})".format(image_signifier_start, image_signifier_end),
                        prompt)
    for section in sections:
        if section.startswith(image_signifier_start) and section.endswith(image_signifier_end):
            section = section[len(image_signifier_start):-len(image_signifier_end)]
            if api_type == "anthropic":
                rendered_prompt.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": get_media_type(section),
                        "data": section,
                    },
                })
            elif api_type in ("openai", "together"):
                rendered_prompt.append({
                    "type": "image_url",
                    "image_url": {
                        "url": section,
                    },
                })
            elif api_type == "mistralai":
                rendered_prompt.append({
                    "type": "image_url",
                    "image_url": section,
                })
            else:
                assert False, "Unrecognized api_type '{}'".format(api_type)
        else:
            rendered_prompt.append({
                "type": "text",
                "text": section
            })
    logging.info("Rendered prompt:'{}…'".format(str(rendered_prompt)[:100]))
    return rendered_prompt


def encode_multimodal_prompt(prompt, api_type, resize_images_to=None):
    encoded_prompt = copy.deepcopy(prompt)
    for message in encoded_prompt:
        if message["type"].startswith("image"):

            if api_type == "anthropic":
                if message["source"]["data"].startswith("http"):
                    message["source"]["data"] = encode_image_from_url(
                        url=message["source"]["data"],
                        resize_to=resize_images_to)
                else:
                    message["source"]["data"] = encode_image_from_file(
                        filepath=message["source"]["data"],
                        resize_to=resize_images_to)

            elif api_type == "openai":
                # Even though OpenAI can accept image URLs directly, encode the image locally in case it needs to be resized
                if message["image_url"]["url"].startswith("http"):
                    encoded_image = encode_image_from_url(
                        url=message["image_url"]["url"],
                        resize_to=resize_images_to)
                else:
                    encoded_image = encode_image_from_file(
                        filepath=message["image_url"]["url"],
                        resize_to=resize_images_to)
                media_type = get_media_type(
                    path=message["image_url"]["url"])
                message["image_url"]["url"] = "data:{};base64,{}".format(
                    media_type, encoded_image)

            elif api_type == "mistralai":
                if message["image_url"].startswith("http"):
                    encoded_image = encode_image_from_url(
                        url=message["image_url"],
                        resize_to=resize_images_to)
                else:
                    encoded_image = encode_image_from_file(
                        filepath=message["image_url"],
                        resize_to=resize_images_to)
                media_type = get_media_type(path=message["image_url"])
                message["image_url"] = "data:{};base64,{}".format(
                    media_type, encoded_image)

            elif api_type == "together":  # As of now, the together.ai API seems to only process images from urls, not local files; so images can't be resized dynamically
                assert message["image_url"]["url"].startswith("http")

            else:
                assert False, "Unrecognized api_type '{}'".format(api_type)
    return encoded_prompt


def check_prompt_variables_include_image_type(prompt):
    for name, attributes in prompt["variables"].items():
        if attributes.get("type", None) == "image":
            return True
    return False


def generate_text(prompt,
                  api_key,
                  api_type,
                  model,
                  parameters={},
                  postprocess_fn=None,
                  max_attempts=3,
                  wait_secs=5,
                  resize_images_to=None):

    prompt_type = ("multimodal" if check_prompt_variables_include_image_type(prompt)
                   else "text")

    if prompt_type == "multimodal":
        rendered_prompt = render_multimodal_prompt(
            prompt=prompt, api_type=api_type)
    else:
        rendered_prompt = render_text_prompt(prompt)

    for attempt_i in range(max_attempts):
        try:
            if api_type == "replicate":
                assert prompt_type == "text"
                client = replicate.client.Client(api_token=api_key)
                output = client.run(
                    model, input={"prompt": rendered_prompt, **parameters})
                output = "".join(output)
            elif api_type == "huggingface":
                client = huggingface_hub.InferenceClient(model, token=api_key)
                interaction = client.chat_completion(
                    messages=[{"role": "user",
                               "content": encode_multimodal_prompt(prompt=rendered_prompt, api_type=api_type, resize_images_to=resize_images_to)
                               if prompt_type == "multimodal" else rendered_prompt}],
                    **parameters)
                output = interaction.choices[0].message.content
            elif api_type == "openai":
                client = openai.OpenAI(api_key=api_key)
                interaction = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user",
                               "content": encode_multimodal_prompt(prompt=rendered_prompt, api_type=api_type, resize_images_to=resize_images_to)
                               if prompt_type == "multimodal" else rendered_prompt}],
                    **parameters)
                output = interaction.choices[0].message.content
            elif api_type == "anthropic":
                client = anthropic.Anthropic(api_key=api_key)
                interaction = client.messages.create(
                    model=model,
                    messages=[{"role": "user",
                               "content": encode_multimodal_prompt(prompt=rendered_prompt, api_type=api_type, resize_images_to=resize_images_to)
                               if prompt_type == "multimodal" else rendered_prompt}],
                    **parameters)
                output = interaction.content[0].text
            elif api_type == "together":
                client = together.Together(api_key=api_key)
                interaction = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user",
                               "content": encode_multimodal_prompt(prompt=rendered_prompt, api_type=api_type, resize_images_to=resize_images_to)
                               if prompt_type == "multimodal" else rendered_prompt}],
                    **parameters)
                output = interaction.choices[0].message.content
            elif api_type == "mistralai":
                client = mistralai.Mistral(api_key=api_key)
                interaction = client.chat.complete(
                    model=model,
                    messages=[{"role": "user",
                               "content": encode_multimodal_prompt(prompt=rendered_prompt, api_type=api_type, resize_images_to=resize_images_to)
                               if prompt_type == "multimodal" else rendered_prompt}],
                    **parameters)
                output = interaction.choices[0].message.content
            else:
                assert False, "Unrecognized API type '{}'".format(api_type)
            logging.info(
                "Received response from LLM API: '{}…'".format(output[:100]))
            return rendered_prompt, output
        except Exception as e:
            if isinstance(e, KeyboardInterrupt):
                raise
            logging.info("LLM API failure: {}".format(e))
            output = None
            time.sleep(wait_secs)

    return rendered_prompt, output


def postprocess_text(text,
                     fn_object):
    if fn_object.startswith("lambda ") or fn_object.startswith("def "):
        fn_string = repr(fn_object)[1:-1]
        fn = eval(fn_string)
    else:
        fn = getattr(textgen_postprocess, fn_object)

    try:
        result = fn(text)
    except Exception as e:
        if isinstance(e, KeyboardInterrupt):
            raise
        logging.info("Postprocessing function '{}' failed for text '{}'. Error: {}".format(
            fn_object, text, e))
        result = {}
    return result
