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
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload
import logging

logger = logging.getLogger(__name__)

SCOPES = ['https://www.googleapis.com/auth/spreadsheets',
          'https://www.googleapis.com/auth/drive.file']


def authorize_google(credentials_file="./credentials.json"):
    logging.info("Authorizing google...")
    auth = None
    # The file token.json stores the user's access and refresh tokens, and is
    # created automatically when the authorization flow completes for the first
    # time.
    token_file = os.path.join(os.path.dirname(credentials_file), "token.json")
    if os.path.exists(token_file):
        auth = Credentials.from_authorized_user_file(token_file, SCOPES)
    # If there are no (valid) credentials available, let the user log in.
    if not auth or not auth.valid:
        if auth and auth.expired and auth.refresh_token:
            auth.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                credentials_file, SCOPES)
            auth = flow.run_local_server(port=0)
    # Save the credentials for the next run
    with open(token_file, "w") as token:
        token.write(auth.to_json())
    return auth


def create_sheet(auth, filename):
    try:
        service = build("sheets", "v4", credentials=auth)
        spreadsheet = {"properties": {"title": filename}}
        spreadsheet = (
            service.spreadsheets()
            .create(body=spreadsheet, fields="spreadsheetId")
            .execute()
        )
        spreadsheet_id = spreadsheet.get('spreadsheetId')
        logging.info(f"Spreadsheet ID: {spreadsheet_id}")
        append_sheet_item(spreadsheet_id=spreadsheet_id, item_id="id", model_type="model_type",
                          prompt="prompt", model="model", params="params", output="output")
        return spreadsheet_id
    except HttpError as error:
        print(f"An error occurred: {error}")
        return error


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


def append_textgen_item_to_google(auth,
                                  spreadsheet_id,
                                  item_id,
                                  prompt_alias,
                                  prompt,
                                  model,
                                  params,
                                  output):
    try:
        service = build("sheets", "v4", credentials=auth)
        values = [[item_id, prompt_alias, json.dumps(prompt, ensure_ascii=False) if type(prompt) != str else prompt,
                   model, json.dumps(params, ensure_ascii=False), output]]
        request = {"spreadsheetId": spreadsheet_id,
                   "range": "{}!A1:E1".format("textgen"),
                   "valueInputOption": "RAW",
                   "body": {"values": values}
                   }
        result = (
            service.spreadsheets()
            .values()
            .append(**request)
            .execute()
        )
        logging.info(
            f"{(result.get('updates').get('updatedCells'))} cells appended.")
        return result
    except HttpError as error:
        print(f"An error occurred: {error}")
        return error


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


def append_imggen_item_to_google(auth,
                                 spreadsheet_id,
                                 item_id,
                                 prompt,
                                 model,
                                 params,
                                 output_urls):
    try:
        service = build("sheets", "v4", credentials=auth)
        values = [[item_id, prompt, model,
                   json.dumps(params, ensure_ascii=False), json.dumps(output_urls, ensure_ascii=False)]]
        request = {"spreadsheetId": spreadsheet_id,
                   # model_type is the sheet name
                   "range": "{}!A1:E1".format("imggen"),
                   "valueInputOption": "RAW",
                   "body": {"values": values}
                   }
        result = (
            service.spreadsheets()
            .values()
            .append(**request)
            .execute()
        )
        logging.info(
            f"{(result.get('updates').get('updatedCells'))} cells appended.")
        return result
    except HttpError as error:
        print(f"An error occurred: {error}")
        return error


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


def append_illustration_item_to_google(auth,
                                       spreadsheet_id,
                                       illustration_id,
                                       fragmentation_textgen_id,
                                       description_textgen_id,
                                       story,
                                       position,
                                       fragment,
                                       description,
                                       imggen_id,
                                       url,
                                       data_tags,
                                       condition):
    try:
        service = build("sheets", "v4", credentials=auth)
        values = [[illustration_id, fragmentation_textgen_id, description_textgen_id, story,
                   position, fragment, description, imggen_id, url, json.dumps(data_tags, ensure_ascii=False), condition]]
        request = {"spreadsheetId": spreadsheet_id,
                   # 'illustrations' is the sheet name
                   "range": "{}!A1:E1".format("illustrations"),
                   "valueInputOption": "RAW",
                   "body": {"values": values}
                   }
        result = (
            service.spreadsheets()
            .values()
            .append(**request)
            .execute()
        )
        logging.info(
            f"{(result.get('updates').get('updatedCells'))} cells appended.")
        return result
    except HttpError as error:
        print(f"An error occurred: {error}")
        return error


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


def append_rating_item_to_google(auth,
                                 spreadsheet_id,
                                 illustration_id,
                                 rater_alias,
                                 rating_textgen_id,
                                 score,
                                 criteria_textgen_id=None,
                                 criteria_response=None,
                                 explanation=None):
    try:
        service = build("sheets", "v4", credentials=auth)
        values = [[illustration_id, rater_alias,
                   rating_textgen_id, criteria_textgen_id,
                   score, json.dumps(criteria_response, ensure_ascii=False) if criteria_response else explanation]]
        request = {"spreadsheetId": spreadsheet_id,
                   # 'ratings' is the sheet name
                   "range": "{}!A1:E1".format("ratings"),
                   "valueInputOption": "RAW",
                   "body": {"values": values}
                   }
        result = (
            service.spreadsheets()
            .values()
            .append(**request)
            .execute()
        )
        logging.info(
            f"{(result.get('updates').get('updatedCells'))} cells appended.")
        return result
    except HttpError as error:
        print(f"An error occurred: {error}")
        return error


def read_sheet(auth,
               spreadsheet_id,
               sheet_name):
    try:
        service = build("sheets", "v4", credentials=auth)
        result = (
            service.spreadsheets()
            .values()
            .get(spreadsheetId=spreadsheet_id, range=sheet_name)
            .execute()
        )
        rows = result.get("values", [])
        print(f"{len(rows)} rows retrieved")
        return rows
    except HttpError as error:
        print(f"An error occurred: {error}")
        return error


def upload_file_from_url_to_drive(auth,
                                  url,
                                  imggen_id):
    filetype = url.split(".")[-1]
    if filetype == ".jpg":
        filetype = ".jpeg"
    filename = "{}.{}".format(imggen_id, filetype)
    filepath = os.path.join(tempfile.gettempdir(),
                            filename)
    urllib.request.urlretrieve(url, filepath)
    try:
        # create drive api client
        service = build("drive", "v3", credentials=auth)
        file_metadata = {"name": filename,
                         "parents": ["11IzzlbEWj-7qxWB_qqJfYT6o1c7MjgUr"]}
        media = MediaFileUpload(filepath, mimetype="image/{}".format(filetype))
        file = (
            service.files()
            .create(body=file_metadata, media_body=media, fields="id")
            .execute()
        )
        print(f'File ID: {file.get("id")}')
        google_drive_url = "https://drive.google.com/file/d/{}".format(
            file.get("id"))

    except HttpError as error:
        print(f"An error occurred: {error}")
        google_drive_url = None

    return google_drive_url


def download_file_from_drive(auth,
                             url):
    file_id = url.split("/")[-1]
    try:
        # create drive api client
        service = build("drive", "v3", credentials=auth)
        request = service.files().get_media(fileId=file_id)
        file = io.BytesIO()
        downloader = MediaIoBaseDownload(file, request)
        done = False
        while done is False:
            status, done = downloader.next_chunk()
            print(f"Download {int(status.progress() * 100)}.")
        blob = file.getvalue()
        filepath = os.path.join(tempfile.gettempdir(),
                                "{}.jpeg".format(file_id))
        with open(filepath, "wb") as f:
            f.write(blob)
    except HttpError as error:
        print(f"An error occurred: {error}")
        filepath = None
    return filepath
