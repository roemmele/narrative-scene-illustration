import os
import itertools
import pandas
import math
from IPython.display import HTML
from .utils import load_json, encode_image_from_file, create_html_display_for_image_file
from .data_logging import load_sheet_as_dataframe


def make_illustration_sequence_display(illustration_sequence,
                                       top_text_display="fragment",
                                       bottom_text_display="description",
                                       rating_display="score",
                                       tooltip_display="description",
                                       explanation_display="explanation",
                                       n_panels_per_row=4,
                                       n_columns_per_panel=2,
                                       panel_width_pixels=300,
                                       panel_height_pixels=300,
                                       top_text_font_size=12,
                                       bottom_text_font_size=11,
                                       explanation_height_pixels=300,
                                       max_explanation_chars=None,
                                       placeholder_image=None):

    rows = []
    for panel_row in itertools.batched(illustration_sequence, n=n_panels_per_row):
        # Add padding between panel rows
        rows.append("<tr><td style='height:20px'></td></tr>")

        # Add top text row
        if top_text_display != "none":
            top_texts = []
            for illustration in panel_row:
                text = illustration[top_text_display]
                top_texts.append(
                    f"<td style='text-align:left;font-size:{top_text_font_size}px'>{text}</td>")
            rows.append(f"<tr>{''.join(top_texts)}</tr>")

        # Add image row
        image_cells = []
        for illustration in panel_row:
            if illustration.get("images"):
                for image in illustration["images"]:
                    url = image["url"] if image["url"] else placeholder_image
                    tooltip = illustration.get(
                        tooltip_display, "").replace('"', "''")
                    image_cells.append(
                        f'<td style="vertical-align:bottom;width:{panel_width_pixels}px;height:{panel_height_pixels}px">'
                        f'<img src={url} title="{tooltip}" style="border:1px solid #000000" '
                        f'height={panel_height_pixels}px width={panel_width_pixels}px></td>'
                    )
        rows.append(f"<tr>{''.join(image_cells)}</tr>")

        # Add bottom text row
        if bottom_text_display != "none":
            bottom_texts = []
            for illustration in panel_row:
                text = illustration[bottom_text_display]
                bottom_texts.append(
                    f"<td style='text-align:left;vertical-align:top;font-size:{bottom_text_font_size}px'><i>{text}</i></td>"
                )
            rows.append(f"<tr>{''.join(bottom_texts)}</tr>")

    return HTML(f"<table style='font-family:\"Helvetica Neue\",Helvetica,Arial,sans-serif'>{''.join(rows)}</table>")


def display_illustrations(illustrations, image_columns=[], select_columns=None):
    if not isinstance(illustrations, pandas.DataFrame):
        illustrations = pandas.DataFrame(illustrations)
    display_table = illustrations.copy()
    if not select_columns:
        select_columns = list(display_table.columns)
    for image_column in image_columns:
        display_table["{}_image".format(image_column)] = display_table[image_column].apply(
            lambda filepath: create_html_display_for_image_file(filepath)
        )
        select_columns.append("{}_image".format(image_column))
    pandas.options.display.max_colwidth = None
    return HTML(display_table[select_columns].to_html(escape=False, index=False))


def gather_ratings_from_google(default_rating=5):
    ratings_df = load_sheet_as_dataframe(sheet_name="ratings")
    ratings_text = load_sheet_as_dataframe(sheet_name="textgen")
    ratings_df = ratings_df.merge(
        ratings_text, left_on="textgen_id", right_on="id")[["illustration_id", "rater_alias", "textgen_id", "rating", "output"]]
    ratings_df = ratings_df.rename(columns={"output": "rating_text"})
    aligned_ratings = []
    for illustr_id, idxs in ratings_df.groupby("illustration_id").groups.items():
        aligned_item = {}
        for idx in idxs:
            item = ratings_df.loc[idx].to_dict()
            if not aligned_item:
                aligned_item["id"] = item["illustration_id"]
            rater_alias = item.pop("rater_alias")
            try:
                aligned_item["{}_rating".format(
                    rater_alias)] = int(item["rating"])
            except:
                aligned_item["{}_rating".format(rater_alias)] = default_rating
            aligned_item["{}_rating_text".format(
                rater_alias)] = item["rating_text"]
        aligned_ratings.append(aligned_item)
    aligned_ratings = pandas.DataFrame(aligned_ratings)
    aligned_ratings = aligned_ratings.astype({col: "Int64" for col in aligned_ratings.columns
                                              if col.endswith("rating")})
    aligned_ratings = aligned_ratings.set_index("id")
    return aligned_ratings


def gather_illustrations_from_google(include_ratings=True, filter_conditions=None):
    illustrations_df = load_sheet_as_dataframe(sheet_name="illustrations",
                                               filter_conditions=filter_conditions)
    images_df = load_sheet_as_dataframe(sheet_name="imggen").rename(
        columns={"id": "imggen_id"})[["imggen_id", "model"]]
    illustrations_df = illustrations_df.merge(images_df, on="imggen_id")
    if include_ratings:
        ratings_df = gather_ratings()
        illustrations_df = illustrations_df.merge(ratings_df, on="id")
    return illustrations_df


def sequentialize_illustrations(illustrations,
                                group_sequences_by="fragmentation_textgen_id",
                                sort_sequence_by="position",
                                select_columns=None):
    sequences = []
    for idxs in illustrations.groupby(group_sequences_by).groups.values():
        panels = illustrations.loc[idxs]
        if sort_sequence_by:
            panels = panels.sort_values(by=sort_sequence_by)
        panels = [
            {
                k: v
                for k, v in illustr.items()
                if not select_columns or (select_columns and k in select_columns)
            }
            for illustr in panels.to_dict(orient="records")
        ]
        # panels = panels.to_dict(orient="records")
        sequences.append(panels)
    return sequences


def display_sequences(sequences,
                      max_images_per_row=4,
                      show_story=False,
                      show_segments=True,
                      show_captions_tooltip=True,
                      show_urls=False,
                      match_terms=None,
                      max_rows=None):
    html_string = ""
    for i, item in enumerate(sequences):
        if type(item) == dict:
            item = [item]
        if match_terms:
            text = "".join([illustr["fragment"] for illustr in item])
            has_term = any(term in text for term in match_terms)
            if not has_term:
                continue
        html_string += "<table>"
        if show_story:
            html_string += "<tr><td colspan={} style='background-color: gray; font-weight: bold'>{}</td></tr>".format(
                len(item), item[0]["story"]
            )
        for subsequence in itertools.batched(item, n=max_images_per_row):
            html_string += (
                "<tr>"
                + "".join(
                    [
                        '<td><a href={}><img src={} title="{}" style="max-width:400px"></a></td>'.format(
                            illustr["url"],
                            illustr["url"],
                            (
                                illustr["caption"].replace('"', "''")
                                if show_captions_tooltip
                                else ""
                            ),
                        )
                        for illustr in subsequence
                    ]
                )
                + "</tr>"
            )
            if show_segments:
                html_string += (
                    "<tr>"
                    + "".join(
                        [
                            "<td>{}</td>".format(illustr["fragment"])
                            for illustr in subsequence
                        ]
                    )
                    + "</tr>"
                )
        html_string += "</table>"
        if max_rows and i == max_rows:
            break
    display(HTML(html_string))


def display_criteria_aligned_ratings(aligned_ratings):
    ratings_display = []
    for aligned_item in aligned_ratings:
        display_item = {k: v.strip() for k, v in aligned_item.items()
                        if k != "ratings"}
        for alias, alias_rating in aligned_item["ratings"].items():
            for k, v in alias_rating.items():
                display_item["{}_{}".format(alias, k)] = v.strip()
        ratings_display.append(display_item)
    ratings_display = pandas.DataFrame(ratings_display)
    return ratings_display
